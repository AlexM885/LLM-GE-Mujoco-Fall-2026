#!/bin/bash
# Capture contiguous clips from every parallel-seed policy of ONE trained XQC run.
# Produces:
#   $VLM_PILOT_ROOT/probe/policy_<i>/        EPISODES clips each (Stage 1 probe)
#   $VLM_PILOT_ROOT/emit_capture/emit_clip/  1 clip from policy 0 (Stage 2 emissions)
#
# Clip = last 16 rendered frames of a 1000-step episode, one frame every 2 env
# steps (0.1 s at HalfCheetah dt=0.05) -> 1.6 s of steady running. The pilot's
# default (stride 5, bookend frames) is a slideshow, not a clip.
#
# Env in: VLM_PILOT_ROOT, RUN_DIR (trained xqc run dir, with checkpoints/),
#         NUM_POLICIES (default 10), EPISODES (default 3), CAP_ENV (HalfCheetah-v4)
#SBATCH --job-name=vv_probe_set
#SBATCH -p ice-gpu
#SBATCH -t 1:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -C "nvidia-gpu"
#SBATCH --mem 32G
#SBATCH -c 8
#SBATCH --output=run_job_outputs/video_vlm/probe_set_%j.out
set -euo pipefail
: "${VLM_PILOT_ROOT:?}"; : "${RUN_DIR:?}"
NUM_POLICIES="${NUM_POLICIES:-10}"; EPISODES="${EPISODES:-3}"; CAP_ENV="${CAP_ENV:-HalfCheetah-v4}"
ROOT="$(pwd)"; mkdir -p run_job_outputs/video_vlm
module load cuda
source "$ROOT/sota/XQC/pace/env.sh"
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
COMMON=(--run-dir "$RUN_DIR" --env "$CAP_ENV" --max-steps 1000 --render-stride 2 --start-n 0 --end-n 16 --max-side 336)
for i in $(seq 0 $((NUM_POLICIES-1))); do
  python sota/XQC/capture_xqc_rollout.py "${COMMON[@]}" --seed-index "$i" --episodes "$EPISODES" \
    --out-dir "$VLM_PILOT_ROOT/probe/policy_$i"
done
python sota/XQC/capture_xqc_rollout.py "${COMMON[@]}" --seed-index 0 --episodes 1 \
  --out-dir "$VLM_PILOT_ROOT/emit_capture/emit_clip"
echo "probe clips: $(ls -d $VLM_PILOT_ROOT/probe/policy_* | wc -l) policies x $EPISODES episodes"
