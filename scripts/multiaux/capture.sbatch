#!/bin/bash
# Stage 1a: record the rollouts the VLM watches. For every parent in
# PARENTS_FILE ("<gene_id> <top|bottom> <run_dir>", from select_parents.py) roll
# out seed 0 of its trained actor on the plain Walker2d-v5 env and write frames,
# telemetry.json, states.npz and manifest.json to
# $CAPTURE_ROOT/<gene_id> (default $MULTIAUX_ROOT/stage1/captures;
# sota/XQC/capture_xqc_rollout.py).
# GPU node only for EGL rendering, which needs the NVIDIA driver: -C nvidia-gpu
# (every NVIDIA type; AMD nodes have no NVIDIA EGL and JAX here is CUDA-only).
#
#SBATCH --job-name=ma-capture
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C nvidia-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=multiaux-%x-%j.out
#
# Environment in: MULTIAUX_ROOT, MULTIAUX_REPO (common.sh defaults),
#   PARENTS_FILE (default $MULTIAUX_ROOT/stage1/parents.txt), ENV_ID (Walker2d-v5),
#   MIN_TOP (2), MIN_BOTTOM (2): fewer successful captures of a role fails the job,
#   so the emit job (afterok) never runs on a lopsided contrast.
#   CAPTURE_ROOT ($MULTIAUX_ROOT/stage1/captures): where the captures go.
#   EPISODES (1): episodes rolled out per gene (--episodes; reset seeds 1000,
#   1001, ...). All of them go to states.npz and telemetry.json. The axis
#   discovery screen (src/axis_discovery.py, AXES.md) needs EPISODES=3: its
#   stability rule compares an axis between two episodes of the same gene.
#   RENDER_EPISODES (1): frames are written for the first this many episodes
#   only (--render-episodes), so EPISODES=3 still writes one clip per gene and
#   not three times the files (PACE scratch is file-count limited).
# Roles other than top/bottom (any plain name, e.g. "probe" from
# select_probe_genes.py) are accepted only with MIN_TOP=0 MIN_BOTTOM=0; the job
# then fails only when no capture at all succeeded. The VLM perception probe:
#   PARENTS_FILE=$MULTIAUX_ROOT/probe/genes.txt CAPTURE_ROOT=$MULTIAUX_ROOT/probe/captures \
#   MIN_TOP=0 MIN_BOTTOM=0 sbatch --export=ALL scripts/multiaux/capture.sbatch
# A gene with manifest.json + states.npz is already captured and kept. Each capture
# is written to captures/.partial/<gene_id> (same basename: the manifest records
# it as the gene id) and moved into place when complete, so a failed attempt
# never leaves a half-written capture that looks finished.
set -uo pipefail

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/scripts/multiaux/common.sh" || { echo "cannot source common.sh" >&2; exit 1; }
ma_check_repo

PARENTS_FILE="${PARENTS_FILE:-$MULTIAUX_ROOT/stage1/parents.txt}"
ENV_ID="${ENV_ID:-Walker2d-v5}"
MIN_TOP="${MIN_TOP:-2}"
MIN_BOTTOM="${MIN_BOTTOM:-2}"
CAPTURE_ROOT="${CAPTURE_ROOT:-$MULTIAUX_ROOT/stage1/captures}"
EPISODES="${EPISODES:-1}"
RENDER_EPISODES="${RENDER_EPISODES:-1}"
case "$EPISODES$RENDER_EPISODES" in
    *[!0-9]*|"") ma_die "EPISODES=$EPISODES and RENDER_EPISODES=$RENDER_EPISODES must be positive integers" ;;
esac
{ [ "$EPISODES" -ge 1 ] && [ "$RENDER_EPISODES" -ge 1 ]; } \
    || ma_die "EPISODES=$EPISODES and RENDER_EPISODES=$RENDER_EPISODES must be >= 1"
[ -f "$PARENTS_FILE" ] || ma_die "PARENTS_FILE=$PARENTS_FILE does not exist (run select_parents.py)"
mkdir -p "$CAPTURE_ROOT"

echo "[capture] $(hostname) job ${SLURM_JOB_ID:-local}, parents from $PARENTS_FILE, $EPISODES episode(s) per gene (frames for the first $RENDER_EPISODES)"
if command -v module >/dev/null 2>&1; then module load cuda 2>/dev/null || true; fi
nvidia-smi -L 2>/dev/null || echo "[capture] no GPU visible; EGL rendering will likely fail"
nvidia-smi -L >/dev/null 2>&1 && unset JAX_PLATFORMS
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1

captured() { [ -f "$1/manifest.json" ] && [ -f "$1/states.npz" ]; }

OK_TOP=0; OK_BOTTOM=0; OK_ALL=0; FAILED=()
STATUS="$CAPTURE_ROOT/capture_status.tsv"
while read -r GENE ROLE RUN_DIR _; do
    [ -z "${GENE:-}" ] && continue
    [[ "$GENE" == \#* ]] && continue
    case "$ROLE" in
        top|bottom) ;;
        *)  [ "$MIN_TOP" = 0 ] && [ "$MIN_BOTTOM" = 0 ] && ma_is_name "$ROLE" \
                || ma_die "bad role '$ROLE' for $GENE in $PARENTS_FILE (roles other than top/bottom need MIN_TOP=0 MIN_BOTTOM=0)" ;;
    esac
    OUT="$CAPTURE_ROOT/$GENE"
    if captured "$OUT"; then
        echo "[capture] $GENE ($ROLE) already captured"
        RESULT=kept
    else
        echo "[capture] $GENE ($ROLE) from $RUN_DIR"
        PARTIAL="$CAPTURE_ROOT/.partial/$GENE"
        rm -rf "$PARTIAL" && mkdir -p "$CAPTURE_ROOT/.partial"
        ma_in_xqc python "$MULTIAUX_REPO/sota/XQC/capture_xqc_rollout.py" \
            --run-dir "$RUN_DIR" --seed-index 0 --env "$ENV_ID" --out-dir "$PARTIAL" \
            --episodes "$EPISODES" --render-episodes "$RENDER_EPISODES" --max-steps 1000 \
            --frame-mode clip --clip-start 400 --clip-frames 16 \
            --clip-stride 8 --recolor-legs < /dev/null
        RC=$?
        if [ "$RC" -eq 0 ] && captured "$PARTIAL"; then
            rm -rf "$OUT" && mv "$PARTIAL" "$OUT"
            RESULT=captured
        else
            echo "[capture] $GENE FAILED (rc=$RC); partial output left in $PARTIAL"
            RESULT="failed rc=$RC"
        fi
    fi
    if [ "$RESULT" = kept ] || [ "$RESULT" = captured ]; then
        [ "$ROLE" = top ] && OK_TOP=$(( OK_TOP + 1 ))
        [ "$ROLE" = bottom ] && OK_BOTTOM=$(( OK_BOTTOM + 1 ))
        OK_ALL=$(( OK_ALL + 1 ))
    else
        FAILED+=("$GENE")
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "$GENE" "$ROLE" "$RESULT" "$RUN_DIR" >> "$STATUS"
done < "$PARENTS_FILE"

echo "[capture] top ok: $OK_TOP (need $MIN_TOP), bottom ok: $OK_BOTTOM (need $MIN_BOTTOM), all ok: $OK_ALL, failed: ${FAILED[*]:-none}"
if [ "$OK_TOP" -lt "$MIN_TOP" ] || [ "$OK_BOTTOM" -lt "$MIN_BOTTOM" ]; then
    ma_die "not enough captures for the top/bottom contrast; the emit job will not start"
fi
[ "$OK_ALL" -gt 0 ] || ma_die "no capture succeeded"
echo "[capture] done"
