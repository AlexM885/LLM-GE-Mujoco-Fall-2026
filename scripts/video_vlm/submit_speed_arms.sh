#!/usr/bin/env bash
# Submit one speed-probe job per arm (8 jobs). Run in a shell where HF_HOME is set.
#   bash scripts/video_vlm/submit_speed_arms.sh
# Env in: VLM_PILOT_ROOT, optional POOL (default $VLM_PILOT_ROOT/race, the captured clips),
#         RESULTS (default $VLM_PILOT_ROOT/speed_results), ARMS (space separated subset)
set -euo pipefail
: "${VLM_PILOT_ROOT:?}"; : "${HF_HOME:?}"
POOL="${POOL:-$VLM_PILOT_ROOT/race}"; RESULTS="${RESULTS:-$VLM_PILOT_ROOT/speed_results}"
ARMS="${ARMS:-gemma3_8f gemma3_16f gemma4_16f gemma4_video cosmos_video molmo2o_video llava_video smolvlm2_video}"
ls "$POOL"/policy_*/windows.json >/dev/null 2>&1 || { echo "no $POOL/policy_*/windows.json" >&2; exit 1; }
for arm in $ARMS; do
  EXTRA=""
  case "$arm" in cosmos_video) T=6:00:00; EXTRA=" --max-new-tokens 8192" ;; *) T=2:00:00 ;; esac
  jid=$(sbatch --parsable -t "$T" --mem 48G -c 6 -J "vv_speed_$arm" \
        --export="ALL,SCRIPT=speed_probe.py,SCRIPT_ARGS=--pool-root $POOL --arm $arm --out-dir $RESULTS/$arm$EXTRA" \
        scripts/video_vlm/vlm_job.sbatch)
  echo "$arm job=$jid"
done
