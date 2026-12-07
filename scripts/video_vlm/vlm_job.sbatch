#!/bin/bash
# Generic GPU job for the observer env. Runs ONE of the python scripts in this
# folder with the arguments in $SCRIPT_ARGS.
#   sbatch --export=ALL,SCRIPT=probe.py,SCRIPT_ARGS="--model-id X --tag Y ..." scripts/video_vlm/vlm_job.sbatch
# Env in: SCRIPT, SCRIPT_ARGS, HF_HOME (your scratch HF cache, weights pre-downloaded),
#         optional VLM_INPUT_MODE, VLM_FRAME_ORDER, VLM_VIDEO_FPS, VLM_OBSERVER_*
#SBATCH --job-name=vv_vlm
#SBATCH -p ice-gpu
#SBATCH -t 2:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -C "gpu-h200|gpu-h100|gpu-a100|gpu-l40s|gpu-rtxpro-blackwell"
#SBATCH --mem 96G
#SBATCH -c 12
#SBATCH --output=run_job_outputs/video_vlm/vlm_%j.out
set -euo pipefail
: "${SCRIPT:?}"; : "${SCRIPT_ARGS:?}"; : "${HF_HOME:?set HF_HOME to your scratch cache}"
mkdir -p run_job_outputs/video_vlm
module load cuda; module load uv
# FFmpeg libraries for torchcodec (video decoding); gcc must be loaded first on PACE ICE
module load gcc/12.3.0 ffmpeg/7.1-jm6ru4w || echo "WARNING: could not load ffmpeg module"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# transformers 5 otherwise tries to fetch speed-up kernels from the Hub, which fails offline
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
nvidia-smi -L || true
# shellcheck disable=SC2086
env -u VIRTUAL_ENV uv run --isolated --project src/observer_env python scripts/video_vlm/$SCRIPT $SCRIPT_ARGS
