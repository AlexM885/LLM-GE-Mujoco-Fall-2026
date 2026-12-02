#!/bin/bash
# The open-weight VLM that answers evidence-repair requests (scripts/vlm_spool_server.py).
#
#   SPOOL=<dir> sbatch scripts/vlm_spool_server.sbatch            # serve a run's repair spool
#   REPLAY=<list> OUT=<dir> sbatch scripts/vlm_spool_server.sbatch # answer saved requests
#
# Gemma 3 27B in bf16 needs ~55 GB of GPU memory: H100, H200 or A100-80GB.
# LLMGE_REPAIR_VLM=<HF id or path> picks another model; HF_HOME must hold it (offline).
#SBATCH --job-name=vlm_repair
#SBATCH -p ice-gpu
#SBATCH -G 1
#SBATCH -C "H100|H200|A100-80GB"
#SBATCH -t 8:00:00
#SBATCH --mem 96G
#SBATCH -c 8
#SBATCH --output=run_job_outputs/server/vlm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
module load cuda 2>/dev/null; module load uv 2>/dev/null
export HF_HOME="${HF_HOME_VLM:-/storage/ice1/5/8/nsani3/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-${SLURM_JOB_ID:-$$}"
hostname; nvidia-smi -L
if [ -n "${REPLAY:-}" ]; then
    uv run --offline python scripts/vlm_spool_server.py --replay "$REPLAY" --out "$OUT" --max-hours "${MAX_HOURS:-7.6}"
else
    uv run --offline python scripts/vlm_spool_server.py --spool "${SPOOL:?SPOOL is required}" \
        --keep "${KEEP:-$SPOOL/kept}" --max-hours "${MAX_HOURS:-7.6}"
fi
