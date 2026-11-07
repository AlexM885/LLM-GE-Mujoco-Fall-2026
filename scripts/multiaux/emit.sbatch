#!/bin/bash
# Stage 1c: the library emission ablation. A VLM (MODEL_ID, default Gemma-3)
# writes SAMPLES component libraries in each of four modes from the same parents:
#   visual    the parents' real frames (the treatment)
#   blank     same prompt, blank frames          (does the VLM look at the frames?)
#   shuffled  same frames, permuted across parents and time, labels unchanged:
#             each image's parent/group label and time step are wrong (does the
#             correct frame-to-label mapping matter: group attribution and/or
#             order? not specifically motion)
#   text      no frames, text prompt only        (what does the model write unseen?)
# INPUT_FORMAT says how the frames reach the model: images (one image per frame,
# Gemma-3), video (one video per parent, each after its label, for a
# video-native model such as llava-hf/LLaVA-NeXT-Video-7B-32K-hf), or auto
# (video when MODEL_ID or its config architectures say "video").
# src/aux_library.py writes $MULTIAUX_ROOT/stage1/$OUT_NAME/library_*.json; then
# analyze_libraries.py writes report.md / report.json there, including the
# pre-registered pick of the library each mode contributes to Stage 2.
#
#SBATCH --job-name=ma-emit
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-h200|gpu-h100|A100-80GB"
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=multiaux-%x-%j.out
#
# Environment in: MULTIAUX_ROOT, MULTIAUX_REPO (common.sh defaults), and
#   SAMPLES (8)  MODEL_ID (google/gemma-3-27b-it; bf16 27B needs an 80 GB GPU)
#   INPUT_FORMAT (auto | images | video)
#   OUT_NAME (libraries): output dir $MULTIAUX_ROOT/stage1/$OUT_NAME, a plain name.
#     A second model's run (e.g. MODEL_ID=llava-hf/LLaVA-NeXT-Video-7B-32K-hf
#     OUT_NAME=libraries_video) gets its own dir and report; the Stage 2
#     launchers read stage1/libraries only.
#   MODES (visual,blank,shuffled,text)  ENV_ID (Walker2d-v5)  N_COMPONENTS (5)
#   TEMPERATURE (0.7)  TOP_P (0.95)  SEED_BASE (0)  MAX_FRAMES_PER_PARENT (16)
#   MAX_NEW_TOKENS (2048)  MIN_TOP / MIN_BOTTOM (2)
#   MULTIAUX_HF_HOME (/storage/ice1/5/8/nsani3/hf_cache): the HF cache holding
#     MODEL_ID; exported as HF_HOME. The submitting shell's HF_HOME is ignored
#     (sota/XQC/pace/env.sh points it at an empty cache, which breaks the
#     offline load). HF_HUB_OFFLINE (1): the job fails at once when that cache
#     has no snapshot (config.json) of MODEL_ID.
#   MULTIAUX_UV_CACHE_DIR (/storage/ice1/5/8/nsani3/xqc-baseline/cache/uv, the
#     XQC env's existing uv cache, same filesystem): uv's cache for the observer
#     env. A fresh cache would hold another copy of torch + transformers (tens
#     of thousands of files on a file-count-limited scratch).
#   EMIT_EXISTING=keep  run even though the output dir already has libraries
#     (default: refuse, so two emission runs never mix in one report); never
#     into a dir whose emit.env names another MODEL_ID (use OUT_NAME)
# Parents: the genes of $MULTIAUX_ROOT/stage1/parents.txt whose capture finished.
set -euo pipefail

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/scripts/multiaux/common.sh"
ma_check_repo
[ -f "$MULTIAUX_REPO/src/aux_library.py" ] || ma_die "$MULTIAUX_REPO/src/aux_library.py is missing"

SAMPLES="${SAMPLES:-8}"
MODEL_ID="${MODEL_ID:-google/gemma-3-27b-it}"
INPUT_FORMAT="${INPUT_FORMAT:-auto}"
OUT_NAME="${OUT_NAME:-libraries}"
case "$INPUT_FORMAT" in auto|images|video) ;; *) ma_die "INPUT_FORMAT must be auto, images or video, got '$INPUT_FORMAT'" ;; esac
ma_is_name "$OUT_NAME" && [ "$OUT_NAME" != . ] && [ "$OUT_NAME" != .. ] \
    || ma_die "OUT_NAME must be a plain directory name (letters, digits, . _ -), got '$OUT_NAME'"
[ "$OUT_NAME" != captures ] || ma_die "OUT_NAME=captures is the capture directory; pick another name"
MODES="${MODES:-visual,blank,shuffled,text}"
ENV_ID="${ENV_ID:-Walker2d-v5}"
N_COMPONENTS="${N_COMPONENTS:-5}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
SEED_BASE="${SEED_BASE:-0}"
MAX_FRAMES_PER_PARENT="${MAX_FRAMES_PER_PARENT:-16}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MIN_TOP="${MIN_TOP:-2}"
MIN_BOTTOM="${MIN_BOTTOM:-2}"
STAGE1="$MULTIAUX_ROOT/stage1"
CAPTURES="$STAGE1/captures"
OUT="$STAGE1/$OUT_NAME"
FITNESS_MAP="$STAGE1/fitness_map.json"
[ -f "$STAGE1/parents.txt" ] || ma_die "$STAGE1/parents.txt missing (run launch_stage1.sh)"
[ -f "$FITNESS_MAP" ] || ma_die "$FITNESS_MAP missing (select_parents.py writes it)"

# Parents = selected genes whose capture is complete (capture.sbatch).
TOP=(); BOTTOM=()
while read -r GENE ROLE _; do
    [ -z "${GENE:-}" ] && continue
    [ -f "$CAPTURES/$GENE/manifest.json" ] && [ -f "$CAPTURES/$GENE/states.npz" ] || { echo "[emit] $GENE: no complete capture, left out"; continue; }
    case "$ROLE" in top) TOP+=("$GENE") ;; bottom) BOTTOM+=("$GENE") ;; esac
done < "$STAGE1/parents.txt"
[ "${#TOP[@]}" -ge "$MIN_TOP" ] && [ "${#BOTTOM[@]}" -ge "$MIN_BOTTOM" ] \
    || ma_die "captured parents: ${#TOP[@]} top, ${#BOTTOM[@]} bottom (need $MIN_TOP and $MIN_BOTTOM)"
TOP_IDS=$(IFS=,; echo "${TOP[*]}")
BOTTOM_IDS=$(IFS=,; echo "${BOTTOM[*]}")

mkdir -p "$OUT"
if compgen -G "$OUT/library_*.json" >/dev/null; then
    [ "${EMIT_EXISTING:-refuse}" = keep ] \
        || ma_die "$OUT already has library_*.json; move it aside, set OUT_NAME to write elsewhere, or set EMIT_EXISTING=keep"
    # keep never puts a second model's libraries next to the first's (one report, Stage 2 picks).
    PREV_MODEL=""
    if [ -f "$OUT/emit.env" ]; then
        PREV_MODEL=$(sed -n 's/^MODEL_ID=//p' "$OUT/emit.env" | tail -n 1)
    fi
    [ -z "$PREV_MODEL" ] || [ "$PREV_MODEL" = "$(printf '%q' "$MODEL_ID")" ] \
        || ma_die "$OUT holds libraries of MODEL_ID=$PREV_MODEL; EMIT_EXISTING=keep would mix $MODEL_ID's into them; set OUT_NAME to write elsewhere"
fi

# Not the submitting shell's HF_HOME: env.sh sets it to an empty per-user cache.
export HF_HOME="${MULTIAUX_HF_HOME:-/storage/ice1/5/8/nsani3/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
ma_check_hf_model "$HF_HOME" "$MODEL_ID" "$HF_HUB_OFFLINE"

echo "[emit] $(hostname) job ${SLURM_JOB_ID:-local}: $MODEL_ID (input format $INPUT_FORMAT), modes $MODES x $SAMPLES samples -> $OUT"
echo "[emit] top: $TOP_IDS   bottom: $BOTTOM_IDS"
if command -v module >/dev/null 2>&1; then
    module load cuda 2>/dev/null || true
    module load uv 2>/dev/null || true
fi
command -v uv >/dev/null 2>&1 || ma_die "uv not found (module load uv)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# The observer env resolves a current torch, whose CUDA builds ship no kernels for
# pre-Ampere GPUs (V100 sm_70, RTX6000 sm_75): the model loads, then the first
# generate fails with "no kernel image is available". Refuse those nodes up front.
MIN_COMPUTE_CAP="${MIN_COMPUTE_CAP:-8.0}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)
if [ -n "$CAP" ] && awk -v c="$CAP" -v m="$MIN_COMPUTE_CAP" 'BEGIN { exit !(c + 0 < m + 0) }'; then
    ma_die "GPU compute capability $CAP < $MIN_COMPUTE_CAP: current torch has no kernels for it; submit with -C \"gpu-a100|gpu-a40|gpu-l40s|gpu-h100|gpu-h200\""
fi

export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# An existing cache on the same filesystem: uv hardlinks from it into the
# observer venv, so the venv adds no second copy of torch's files.
export UV_CACHE_DIR="${MULTIAUX_UV_CACHE_DIR:-/storage/ice1/5/8/nsani3/xqc-baseline/cache/uv}"
[ -d "$UV_CACHE_DIR" ] || echo "[emit] WARNING: uv cache $UV_CACHE_DIR does not exist; creating a fresh one (a full torch install's worth of files)"
mkdir -p "$UV_CACHE_DIR"

{
    echo "# emit.sbatch settings, $(date '+%F %T') job ${SLURM_JOB_ID:-local}"
    printf '%s=%q\n' MODEL_ID "$MODEL_ID" INPUT_FORMAT "$INPUT_FORMAT" OUT_NAME "$OUT_NAME" \
        MODES "$MODES" SAMPLES "$SAMPLES" TEMPERATURE "$TEMPERATURE" \
        TOP_P "$TOP_P" SEED_BASE "$SEED_BASE" N_COMPONENTS "$N_COMPONENTS" \
        MAX_FRAMES_PER_PARENT "$MAX_FRAMES_PER_PARENT" MAX_NEW_TOKENS "$MAX_NEW_TOKENS" \
        TOP_IDS "$TOP_IDS" BOTTOM_IDS "$BOTTOM_IDS" ENV_ID "$ENV_ID" HF_HOME "$HF_HOME" \
        HF_HUB_OFFLINE "$HF_HUB_OFFLINE" UV_CACHE_DIR "$UV_CACHE_DIR" \
        GIT_COMMIT "$(git -C "$MULTIAUX_REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
} > "$OUT/emit.env"

cd "$MULTIAUX_REPO"
# aux_library.py exits 1 when no library at all was usable and 2 on
# misconfiguration; the analysis still runs on whatever it wrote, then the job fails.
EMIT_RC=0
env -u VIRTUAL_ENV uv run --isolated --project src/observer_env python src/aux_library.py \
    --capture-root "$CAPTURES" \
    --top-gene-ids "$TOP_IDS" --bottom-gene-ids "$BOTTOM_IDS" \
    --env-id "$ENV_ID" --modes "$MODES" --samples "$SAMPLES" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" --seed-base "$SEED_BASE" \
    --model-id "$MODEL_ID" --backend hf --out-dir "$OUT" \
    --max-frames-per-parent "$MAX_FRAMES_PER_PARENT" --n-components "$N_COMPONENTS" \
    --max-new-tokens "$MAX_NEW_TOKENS" --fitness-map "$FITNESS_MAP" \
    --input-format "$INPUT_FORMAT" || EMIT_RC=$?

compgen -G "$OUT/library_*.json" >/dev/null || ma_die "aux_library.py (rc=$EMIT_RC) wrote no library_*.json to $OUT"

# Analysis + picks. Needs the XQC venv: every library is re-validated with the
# exact loader the training env uses (xqc/envs/multi_aux.py). Exit 2 = a mode
# has no usable library.
ANALYZE_RC=0
ma_in_xqc python "$MULTIAUX_REPO/scripts/multiaux/analyze_libraries.py" --library-dir "$OUT" \
    --modes "$MODES" --hand-library "$MULTIAUX_REPO/sota/XQC/aux_libraries/hand_walker2d.json" || ANALYZE_RC=$?
[ "$EMIT_RC" -eq 0 ] || ma_die "aux_library.py exited $EMIT_RC (see above); report: $OUT/report.md"
[ "$ANALYZE_RC" -eq 0 ] || ma_die "analyze_libraries.py exited $ANALYZE_RC (2 = a mode has no usable library); report: $OUT/report.md"
echo "[emit] done: $OUT/report.md"
