#!/usr/bin/env bash
# Submit one race-probe job per arm (8 jobs). Run in a shell where HF_HOME is set.
#   bash scripts/video_vlm/submit_race_arms.sh
# Env in: VLM_PILOT_ROOT, optional PAIRS (default $VLM_PILOT_ROOT/race_pairs),
#         RESULTS (default $VLM_PILOT_ROOT/race_results), ARMS (space separated subset)
set -euo pipefail
: "${VLM_PILOT_ROOT:?}"; : "${HF_HOME:?}"
PAIRS="${PAIRS:-$VLM_PILOT_ROOT/race_pairs}"; RESULTS="${RESULTS:-$VLM_PILOT_ROOT/race_results}"
ARMS="${ARMS:-gemma3_8f gemma3_16f gemma4_16f gemma4_video cosmos_video molmo2o_video llava_video smolvlm2_video}"
[ -f "$PAIRS/pairs.json" ] || { echo "missing $PAIRS/pairs.json (run build_race_pairs.py first)" >&2; exit 1; }
for arm in $ARMS; do
  EXTRA=""
  case "$arm" in cosmos_video) T=6:00:00; EXTRA=" --max-new-tokens 8192" ;; *) T=2:00:00 ;; esac
  jid=$(sbatch --parsable -t "$T" --mem 48G -c 6 -J "vv_race_$arm" \
        --export="ALL,SCRIPT=race_probe.py,SCRIPT_ARGS=--queries $PAIRS --arm $arm --out-dir $RESULTS/$arm$EXTRA" \
        scripts/video_vlm/vlm_job.sbatch)
  echo "$arm job=$jid"
done
