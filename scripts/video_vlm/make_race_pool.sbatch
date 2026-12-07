#!/bin/bash
# Capture the race-probe clip pool: ONE deterministic episode per trained policy, cut into
# fixed-camera windows (16 frames, stride 2 = 1.6 s, no floor) with measured speeds.
#   $VLM_PILOT_ROOT/race/policy_<i>/windows.json + windows/<id>/frame_XX.png
#
#   RUN_DIR=$VLM_PILOT_ROOT/xqc_control_runs/xqc_pilot_seed sbatch scripts/video_vlm/make_race_pool.sbatch
#   RUN_DIR=... POOL_NAME=race_confirm BASE_RESET_SEED=5000 sbatch ...   (fresh clips for confirmation)
#
# Env in: VLM_PILOT_ROOT, RUN_DIR, optional NUM_POLICIES (10), POOL_NAME (race),
#         BASE_RESET_SEED (1000), CAP_ENV (HalfCheetah-v4)
#SBATCH --job-name=vv_race_pool
#SBATCH -p ice-gpu
#SBATCH -t 1:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -C "nvidia-gpu"
#SBATCH --mem 32G
#SBATCH -c 8
#SBATCH --output=run_job_outputs/video_vlm/race_pool_%j.out
set -euo pipefail
: "${VLM_PILOT_ROOT:?}"; : "${RUN_DIR:?}"
NUM_POLICIES="${NUM_POLICIES:-10}"; POOL_NAME="${POOL_NAME:-race}"
BASE_RESET_SEED="${BASE_RESET_SEED:-1000}"; CAP_ENV="${CAP_ENV:-HalfCheetah-v4}"
ROOT="$(pwd)"; mkdir -p run_job_outputs/video_vlm
module load cuda
source "$ROOT/sota/XQC/pace/env.sh"
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
for i in $(seq 0 $((NUM_POLICIES-1))); do
  python sota/XQC/capture_xqc_race_pool.py --run-dir "$RUN_DIR" --env "$CAP_ENV" \
    --seed-index "$i" --base-reset-seed "$BASE_RESET_SEED" \
    --out-dir "$VLM_PILOT_ROOT/$POOL_NAME/policy_$i"
done
echo "race pool: $(ls -d $VLM_PILOT_ROOT/$POOL_NAME/policy_* | wc -l) policies"
