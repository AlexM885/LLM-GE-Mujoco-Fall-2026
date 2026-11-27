#!/usr/bin/env bash
# Stage 2b: submit one XQC training job per independent unit.
#   - model arm : one job per emission file  emit_<kk>.json  (aux reward ON)
#   - control   : TAG=control, K replicate jobs, aux reward OFF (same job shape)
# Every job trains PILOT_NUM_SEEDS seeds; its unit value = mean over those seeds.
#
#   TAG=gemma4_video K=6 bash scripts/video_vlm/submit_arms.sh
#   TAG=control      K=6 bash scripts/video_vlm/submit_arms.sh
#
# To ADD units later: K_START=6 K=6 (submits indices 6..11; emissions must exist).
# Env in: VLM_PILOT_ROOT, TAG, K, optional K_START (0), PILOT_ENV (HalfCheetah-v4),
#         PILOT_TIMESTEPS (100000), PILOT_NUM_SEEDS (3), SEED_BASE (1000)
set -euo pipefail
: "${VLM_PILOT_ROOT:?}"; : "${TAG:?}"; : "${K:?}"
export PILOT_ENV="${PILOT_ENV:-HalfCheetah-v4}" PILOT_TIMESTEPS="${PILOT_TIMESTEPS:-100000}" \
       PILOT_NUM_SEEDS="${PILOT_NUM_SEEDS:-3}"
SEED_BASE="${SEED_BASE:-1000}"; K_START="${K_START:-0}"
# each TAG gets its own seed block so no two jobs anywhere share a base seed
TAG_BLOCK=$(( $(printf '%s' "$TAG" | cksum | cut -d' ' -f1) % 1000 ))
mkdir -p run_job_outputs/vlm_pilot_xqc
for k in $(seq "$K_START" $((K_START+K-1))); do
  kk=$(printf '%02d' "$k")
  export ARM="${TAG}_e${kk}" PILOT_BASE_SEED=$(( SEED_BASE + 100000*TAG_BLOCK + 1000*k ))
  if [ "$TAG" = "control" ]; then
    unset LLMGE_AUX_REWARD_CACHE || true
  else
    f="$VLM_PILOT_ROOT/emissions/$TAG/emit_${kk}.json"
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
    export LLMGE_AUX_REWARD_CACHE="$f"
  fi
  jid=$(sbatch --parsable --job-name="vv_${ARM}" scripts/vlm_pilot/04_train_xqc_arm.sbatch)
  echo "$ARM base_seed=$PILOT_BASE_SEED job=$jid"
done
