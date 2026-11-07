#!/bin/bash
# VLM perception probe (exploratory): one model answers multiple-choice questions
# about single captured Walker2d-v5 clips (real / shuffled / blank frames), with
# ground truth from the recorded states (src/vlm_probe.py), then
# scripts/multiaux/analyze_probe.py writes a single-model report next to OUT.
# No telemetry, fitness, gene id or step number reaches the model.
#
#   # once: genes and captures (login node, then one capture job)
#   python3 scripts/multiaux/select_probe_genes.py --out-dir $MULTIAUX_ROOT/probe
#   PARENTS_FILE=$MULTIAUX_ROOT/probe/genes.txt CAPTURE_ROOT=$MULTIAUX_ROOT/probe/captures \
#       MIN_TOP=0 MIN_BOTTOM=0 sbatch --export=ALL scripts/multiaux/capture.sbatch
#   # per model (Gemma-3-27B in bf16 needs an 80 GB GPU: pass the -C below)
#   MODEL_ID=google/gemma-3-27b-it INPUT_FORMAT=images \
#       sbatch -C "gpu-h100|gpu-h200|A100-80GB" --export=ALL scripts/multiaux/probe_vlm.sbatch
#   MODEL_ID=llava-hf/LLaVA-NeXT-Video-7B-32K-hf INPUT_FORMAT=video VIDEO_TOKENS_PER_FRAME=144 \
#       sbatch --export=ALL scripts/multiaux/probe_vlm.sbatch
#   # every model in one report
#   python3 scripts/multiaux/analyze_probe.py $MULTIAUX_ROOT/probe/*.jsonl --out-dir $MULTIAUX_ROOT/probe/report
#
#SBATCH --job-name=ma-probe-vlm
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-a100|gpu-a40|gpu-l40s|gpu-h100|gpu-h200"
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=multiaux-%x-%j.out
#
# Environment in: MULTIAUX_ROOT, MULTIAUX_REPO (common.sh defaults), and
#   MODEL_ID (required)  INPUT_FORMAT (auto | images | video; auto = video when the
#     id or its config architectures say video)
#   CAPTURE_ROOT ($MULTIAUX_ROOT/probe/captures)  GENES_FILE ($MULTIAUX_ROOT/probe/genes.txt)
#   OUT ($MULTIAUX_ROOT/probe/<model-slug>.jsonl; slug = MODEL_ID with / -> --, or a
#     local model directory's basename). OVERWRITE=1 replaces an existing OUT.
#   CONDITIONS (real,shuffled,blank)  QUESTIONS (all)  SEED (0)  TEMPERATURE (0 = greedy)
#   TOP_P (1.0)  MAX_NEW_TOKENS (24)  MIN_FRAMES (16)
#   VIDEO_TOKENS_PER_FRAME (empty = not checked; LLaVA-NeXT-Video-7B: 144)
#   MIN_GPU_MEM_GB (75 when MODEL_ID contains 27b, else 0): the job fails at once
#     on a smaller GPU instead of offloading the model to the CPU.
#   MULTIAUX_HF_HOME (/storage/ice1/5/8/nsani3/hf_cache), HF_HUB_OFFLINE (1),
#   MULTIAUX_UV_CACHE_DIR, MIN_COMPUTE_CAP (8.0): as in emit.sbatch.
set -euo pipefail

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/scripts/multiaux/common.sh"
ma_check_repo
[ -f "$MULTIAUX_REPO/src/vlm_probe.py" ] || ma_die "$MULTIAUX_REPO/src/vlm_probe.py is missing"

[ -n "${MODEL_ID:-}" ] || ma_die "MODEL_ID must be set (e.g. google/gemma-3-27b-it or llava-hf/LLaVA-NeXT-Video-7B-32K-hf)"
INPUT_FORMAT="${INPUT_FORMAT:-auto}"
case "$INPUT_FORMAT" in auto|images|video) ;; *) ma_die "INPUT_FORMAT must be auto, images or video, got '$INPUT_FORMAT'" ;; esac
PROBE_DIR="$MULTIAUX_ROOT/probe"
CAPTURE_ROOT="${CAPTURE_ROOT:-$PROBE_DIR/captures}"
GENES_FILE="${GENES_FILE:-$PROBE_DIR/genes.txt}"
if [ -d "$MODEL_ID" ]; then
    SLUG=$(basename "$MODEL_ID")
else
    SLUG="${MODEL_ID//\//--}"
fi
SLUG=$(printf '%s' "$SLUG" | tr -c 'A-Za-z0-9._-' '_')
OUT="${OUT:-$PROBE_DIR/$SLUG.jsonl}"
CONDITIONS="${CONDITIONS:-real,shuffled,blank}"
QUESTIONS="${QUESTIONS:-all}"
SEED="${SEED:-0}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-1.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
MIN_FRAMES="${MIN_FRAMES:-16}"
VIDEO_TOKENS_PER_FRAME="${VIDEO_TOKENS_PER_FRAME:-}"
case "${MODEL_ID,,}" in *27b*) DEFAULT_MIN_MEM=75 ;; *) DEFAULT_MIN_MEM=0 ;; esac
MIN_GPU_MEM_GB="${MIN_GPU_MEM_GB:-$DEFAULT_MIN_MEM}"
ma_is_uint "$SEED" && ma_is_uint "$MAX_NEW_TOKENS" && ma_is_uint "$MIN_FRAMES" && ma_is_uint "$MIN_GPU_MEM_GB" \
    || ma_die "SEED, MAX_NEW_TOKENS, MIN_FRAMES and MIN_GPU_MEM_GB must be non-negative integers"
[ -z "$VIDEO_TOKENS_PER_FRAME" ] || ma_is_uint "$VIDEO_TOKENS_PER_FRAME" \
    || ma_die "VIDEO_TOKENS_PER_FRAME must be a positive integer or empty"
[ -f "$GENES_FILE" ] || ma_die "GENES_FILE=$GENES_FILE does not exist (run select_probe_genes.py)"
[ -d "$CAPTURE_ROOT" ] || ma_die "CAPTURE_ROOT=$CAPTURE_ROOT does not exist (run capture.sbatch with it)"
case "$OUT" in *.jsonl) ;; *) ma_die "OUT must end in .jsonl, got '$OUT'" ;; esac
OVERWRITE_ARG=()
if [ -e "$OUT" ]; then
    [ "${OVERWRITE:-0}" = 1 ] || ma_die "$OUT exists; set OUT to write elsewhere or OVERWRITE=1 to replace it"
    OVERWRITE_ARG=(--overwrite)
fi
VIDEO_ARG=()
[ -n "$VIDEO_TOKENS_PER_FRAME" ] && VIDEO_ARG=(--video-tokens-per-frame "$VIDEO_TOKENS_PER_FRAME")
mkdir -p "$(dirname "$OUT")"

# Not the submitting shell's HF_HOME: env.sh sets it to an empty per-user cache.
export HF_HOME="${MULTIAUX_HF_HOME:-/storage/ice1/5/8/nsani3/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
ma_check_hf_model "$HF_HOME" "$MODEL_ID" "$HF_HUB_OFFLINE"

echo "[probe-vlm] $(hostname) job ${SLURM_JOB_ID:-local}: $MODEL_ID (input format $INPUT_FORMAT), conditions $CONDITIONS, questions $QUESTIONS -> $OUT"
if command -v module >/dev/null 2>&1; then
    module load cuda 2>/dev/null || true
    module load uv 2>/dev/null || true
fi
command -v uv >/dev/null 2>&1 || ma_die "uv not found (module load uv)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# Current torch ships no kernels for pre-Ampere GPUs (emit.sbatch has the details).
MIN_COMPUTE_CAP="${MIN_COMPUTE_CAP:-8.0}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)
if [ -n "$CAP" ] && awk -v c="$CAP" -v m="$MIN_COMPUTE_CAP" 'BEGIN { exit !(c + 0 < m + 0) }'; then
    ma_die "GPU compute capability $CAP < $MIN_COMPUTE_CAP: current torch has no kernels for it; submit with -C \"gpu-a100|gpu-a40|gpu-l40s|gpu-h100|gpu-h200\""
fi
MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)
if [ "$MIN_GPU_MEM_GB" -gt 0 ] && [[ "$MEM_MIB" =~ ^[0-9]+$ ]] && [ "$MEM_MIB" -lt $(( MIN_GPU_MEM_GB * 1024 )) ]; then
    ma_die "GPU has $MEM_MIB MiB, $MODEL_ID needs >= $MIN_GPU_MEM_GB GB: submit with -C \"gpu-h100|gpu-h200|A100-80GB\""
fi

export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UV_CACHE_DIR="${MULTIAUX_UV_CACHE_DIR:-/storage/ice1/5/8/nsani3/xqc-baseline/cache/uv}"
[ -d "$UV_CACHE_DIR" ] || echo "[probe-vlm] WARNING: uv cache $UV_CACHE_DIR does not exist; creating a fresh one (a full torch install's worth of files)"
mkdir -p "$UV_CACHE_DIR"

{
    echo "# probe_vlm.sbatch settings, $(date '+%F %T') job ${SLURM_JOB_ID:-local}"
    printf '%s=%q\n' MODEL_ID "$MODEL_ID" INPUT_FORMAT "$INPUT_FORMAT" CAPTURE_ROOT "$CAPTURE_ROOT" \
        GENES_FILE "$GENES_FILE" OUT "$OUT" CONDITIONS "$CONDITIONS" QUESTIONS "$QUESTIONS" \
        SEED "$SEED" TEMPERATURE "$TEMPERATURE" TOP_P "$TOP_P" MAX_NEW_TOKENS "$MAX_NEW_TOKENS" \
        MIN_FRAMES "$MIN_FRAMES" VIDEO_TOKENS_PER_FRAME "$VIDEO_TOKENS_PER_FRAME" HF_HOME "$HF_HOME" \
        HF_HUB_OFFLINE "$HF_HUB_OFFLINE" UV_CACHE_DIR "$UV_CACHE_DIR" \
        GIT_COMMIT "$(git -C "$MULTIAUX_REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
} > "${OUT%.jsonl}.env"

cd "$MULTIAUX_REPO"
# vlm_probe.py exits 1 when some request failed (recorded per record) and 2 on
# misconfiguration; a run that stopped early leaves OUT.partial, not OUT.
PROBE_RC=0
env -u VIRTUAL_ENV uv run --isolated --project src/observer_env python src/vlm_probe.py \
    --capture-root "$CAPTURE_ROOT" --genes-file "$GENES_FILE" --model-id "$MODEL_ID" \
    --input-format "$INPUT_FORMAT" --conditions "$CONDITIONS" --questions "$QUESTIONS" \
    --seed "$SEED" --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --max-new-tokens "$MAX_NEW_TOKENS" --min-frames "$MIN_FRAMES" --backend hf --out "$OUT" \
    ${VIDEO_ARG[@]+"${VIDEO_ARG[@]}"} ${OVERWRITE_ARG[@]+"${OVERWRITE_ARG[@]}"} || PROBE_RC=$?

[ -f "$OUT" ] || ma_die "vlm_probe.py (rc=$PROBE_RC) wrote no $OUT (partial records, if any: $OUT.partial)"
ANALYZE_RC=0
ma_in_xqc python "$MULTIAUX_REPO/scripts/multiaux/analyze_probe.py" "$OUT" \
    --out-dir "${OUT%.jsonl}_report" || ANALYZE_RC=$?
[ "$PROBE_RC" -eq 0 ] || ma_die "vlm_probe.py exited $PROBE_RC (failed requests are in $OUT with an error field)"
[ "$ANALYZE_RC" -eq 0 ] || ma_die "analyze_probe.py exited $ANALYZE_RC"
echo "[probe-vlm] done: ${OUT%.jsonl}_report/report.md"
