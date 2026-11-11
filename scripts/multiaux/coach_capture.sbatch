#!/bin/bash
# Coach pilot (scripts/multiaux/COACH.md): record every inner seed of vmapped
# train_arm.sbatch runs. For each "<label> <run_dir>" line of RUNS_FILE and each
# seed index 0..NUM_SEEDS-1, roll out that seed's trained actor on the plain
# Walker2d-v5 env (EPISODES episodes, clip of episode 0 unless NO_RENDER=1) into
# $CAPTURE_ROOT/<label>_i<index> (sota/XQC/capture_xqc_rollout.py). A capture
# with manifest.json + states.npz is kept.
#
#SBATCH --job-name=ma-coachcap
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C nvidia-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=multiaux-%x-%j.out
#
# Environment in: RUNS_FILE, CAPTURE_ROOT (required); NUM_SEEDS (10), EPISODES (3),
#   NO_RENDER (0), ENV_ID (Walker2d-v5), MULTIAUX_ROOT, MULTIAUX_REPO.
set -uo pipefail

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/scripts/multiaux/common.sh" || { echo "cannot source common.sh" >&2; exit 1; }
ma_check_repo

: "${RUNS_FILE:?RUNS_FILE is required}" "${CAPTURE_ROOT:?CAPTURE_ROOT is required}"
NUM_SEEDS="${NUM_SEEDS:-10}"; EPISODES="${EPISODES:-3}"; ENV_ID="${ENV_ID:-Walker2d-v5}"
[ -f "$RUNS_FILE" ] || ma_die "RUNS_FILE=$RUNS_FILE does not exist"
mkdir -p "$CAPTURE_ROOT/.partial"

if command -v module >/dev/null 2>&1; then module load cuda 2>/dev/null || true; fi
nvidia-smi -L >/dev/null 2>&1 && unset JAX_PLATFORMS
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
RENDER_ARGS=(--frame-mode clip --clip-start 400 --clip-frames 16 --clip-stride 8 --recolor-legs --render-episodes 1)
[ "${NO_RENDER:-0}" = 1 ] && RENDER_ARGS=(--no-render)

OK=0; FAILED=()
while read -r LABEL RUN_DIR _; do
    [ -z "${LABEL:-}" ] && continue
    [[ "$LABEL" == \#* ]] && continue
    ma_is_name "$LABEL" || ma_die "bad label '$LABEL' in $RUNS_FILE"
    for (( I = 0; I < NUM_SEEDS; I++ )); do
        OUT="$CAPTURE_ROOT/${LABEL}_i$I"
        if [ -f "$OUT/manifest.json" ] && [ -f "$OUT/states.npz" ]; then OK=$(( OK + 1 )); continue; fi
        PARTIAL="$CAPTURE_ROOT/.partial/${LABEL}_i$I"
        rm -rf "$PARTIAL"
        echo "[coachcap] $LABEL seed index $I from $RUN_DIR"
        if ma_in_xqc python "$MULTIAUX_REPO/sota/XQC/capture_xqc_rollout.py" --run-dir "$RUN_DIR" \
                --seed-index "$I" --env "$ENV_ID" --out-dir "$PARTIAL" --episodes "$EPISODES" \
                --max-steps 1000 "${RENDER_ARGS[@]}" < /dev/null \
                && [ -f "$PARTIAL/manifest.json" ] && [ -f "$PARTIAL/states.npz" ]; then
            rm -rf "$OUT" && mv "$PARTIAL" "$OUT" && OK=$(( OK + 1 ))
        else
            echo "[coachcap] ${LABEL}_i$I FAILED"; FAILED+=("${LABEL}_i$I")
        fi
    done
done < "$RUNS_FILE"
echo "[coachcap] ok: $OK, failed: ${FAILED[*]:-none}"
[ "${#FAILED[@]}" -eq 0 ] || exit 1
