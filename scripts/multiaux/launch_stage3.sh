#!/bin/bash
# Stage 3: the full LLM-GE loop on Walker2d-v5 with per-gene component weights.
# Every gene trains XQC with the fixed library LIBRARY; the LLM evolves its
# hyperparameters, and its component weights (the gene's get_reward_kwargs
# chunk) evolve by numeric mutation/crossover (src/aux_weights.py), never by the
# LLM; fitness is the plain env return. Launch only after Stage 2 passed its gate.
#
#   scripts/multiaux/launch_stage3.sh RUN_NAME N_SERVER_JOBS N_CONTROLLER_JOBS [CONTROLLER_TIME]
#
# RUN_NAME is a directory of the repo checkout ($MULTIAUX_REPO/RUN_NAME), as for
# every scripts/llmge_chain.sh run. This script
#   1. checks the Stage 2b gate (report.json decisions.stage3_gate.passed)
#   2. refuses while any job id in RUN/chain_jobs.txt is still queued or running
#      (a relaunch would start a second chain on the same run; finished ids are fine)
#   3. freezes LIBRARY as RUN/aux_library.json (a relaunch must use the same one)
#   4. writes the seed gene with src/make_multiaux_seed.py: equal weights summing
#      to TOTAL, i.e. the Stage 2 setting the gene starts from
#   5. exports the run options and calls scripts/llmge_chain.sh
# Environment:
#   TOTAL               required: the Stage 2 shaping scale
#   LIBRARY             default: the Stage 1 visual pick (stage1/libraries/report.json)
#   STAGE2_REPORT       default $MULTIAUX_ROOT/stage2b/report.json; FORCE_STAGE3=1 skips the gate
#   XQC_EVAL_TIMESTEPS (300000)  XQC_EVAL_SEEDS (3)  LLMGE_MIGRATION_GEN (0)
#   other LLMGE_* / XQC_* settings pass through to llmge_chain.sh unchanged
# Job ids: RUN/chain_jobs.txt (llmge_chain.sh) and $MULTIAUX_ROOT/stage3/jobs.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
ma_check_repo
ma_warn_other_checkout "$HERE"

[ $# -ge 3 ] || { sed -n '2,26p' "$0"; exit 1; }
RUN_NAME="$1"; N_SERVER="$2"; N_CONTROLLER="$3"; CTIME="${4:-}"
ma_is_name "$RUN_NAME" || ma_die "bad run name: $RUN_NAME"
ma_is_uint "$N_SERVER" && ma_is_uint "$N_CONTROLLER" || ma_die "job counts must be integers"
: "${TOTAL:?TOTAL must be set (the Stage 2 shaping scale)}"
[[ "$TOTAL" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ma_die "bad TOTAL $TOTAL"

[ -f "$MULTIAUX_REPO/src/make_multiaux_seed.py" ] || ma_die "src/make_multiaux_seed.py missing in $MULTIAUX_REPO"
grep -rqs LLMGE_MULTI_AUX "$MULTIAUX_REPO/src/cfg" "$MULTIAUX_REPO/run_improved.py" \
    || ma_die "this checkout's LLM-GE controller does not read LLMGE_MULTI_AUX; genes would ignore the library"

STAGE2_REPORT="${STAGE2_REPORT:-$MULTIAUX_ROOT/stage2b/report.json}"
if [ "${FORCE_STAGE3:-0}" != 1 ]; then
    [ -f "$STAGE2_REPORT" ] || ma_die "$STAGE2_REPORT missing; analyze Stage 2b first (or FORCE_STAGE3=1)"
    GATE=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(((d.get("decisions") or {}).get("stage3_gate") or {}).get("passed"))' "$STAGE2_REPORT")
    [ "$GATE" = True ] || ma_die "Stage 2b gate not passed (stage3_gate.passed=$GATE in $STAGE2_REPORT); FORCE_STAGE3=1 to launch anyway"
else
    echo "WARNING: FORCE_STAGE3=1, launching without the Stage 2 gate" >&2
fi

RUN_DIR="$MULTIAUX_REPO/$RUN_NAME"
# Idempotent relaunch: never a second chain while one of this run's jobs lives.
if [ -f "$RUN_DIR/chain_jobs.txt" ]; then
    RECORDED=$(sed -n 's/^\(servers\|controllers\):[[:space:]]*//p' "$RUN_DIR/chain_jobs.txt" | tr -s ' \n' ' ')
    if [ -n "${RECORDED// /}" ]; then
        # shellcheck disable=SC2086
        LIVE=$(ma_still_active $RECORDED) || ma_die "squeue failed: cannot tell whether $RUN_NAME's jobs ($RUN_DIR/chain_jobs.txt) are still running"
        [ -z "$LIVE" ] || ma_die "$RUN_NAME still has queued or running jobs: $LIVE (from $RUN_DIR/chain_jobs.txt); scancel them or wait before relaunching"
    fi
fi

if [ -z "${LIBRARY:-}" ]; then
    LIBRARY=$(python3 -c 'import json,sys; p=(json.load(open(sys.argv[1])).get("picks") or {}).get("visual"); print(p["path"] if p else "")' \
              "$MULTIAUX_ROOT/stage1/libraries/report.json")
    [ -n "$LIBRARY" ] || ma_die "no visual pick in the Stage 1 report; set LIBRARY"
fi
[ -f "$LIBRARY" ] || ma_die "LIBRARY=$LIBRARY does not exist"

mkdir -p "$RUN_DIR" "$MULTIAUX_ROOT/stage3"
FROZEN="$RUN_DIR/aux_library.json"
if [ -f "$FROZEN" ]; then
    cmp -s "$LIBRARY" "$FROZEN" || ma_die "$RUN_NAME already runs with another library ($FROZEN); pick a new RUN_NAME"
else
    cp "$LIBRARY" "$FROZEN"
fi
SEED_GENE="$RUN_DIR/network_multiaux_seed.py"
if [ -f "$SEED_GENE" ]; then
    echo "[stage3] keeping existing seed gene $SEED_GENE"
else
    ma_in_xqc python "$MULTIAUX_REPO/src/make_multiaux_seed.py" --library "$FROZEN" --total "$TOTAL" --out "$SEED_GENE"
    [ -s "$SEED_GENE" ] || ma_die "make_multiaux_seed.py wrote no $SEED_GENE"
fi

# Nothing from this shell may change how genes are shaped or where they train.
unset JAX_PLATFORMS VIRTUAL_ENV LLMGE_AUX_WEIGHTS LLMGE_AUX_GAMMA LLMGE_AUX_REWARD_CACHE LLMGE_AUX_REWARD_LAM
# LLMGE_AUX_INIT_TOTAL makes the driver check the seed gene's weights against TOTAL.
export LLMGE_MULTI_AUX=1 LLMGE_AUX_LIBRARY="$FROZEN" LLMGE_AUX_MODE=pbrs LLMGE_SEED_NETWORK="$SEED_GENE" \
       LLMGE_AUX_INIT_TOTAL="$TOTAL"
export LLMGE_ROBOT=walker2d LLMGE_SEED=xqc USE_LLM_EMITTERS=0 LLMGE_USE_VLM=0
export XQC_EVAL_TIMESTEPS="${XQC_EVAL_TIMESTEPS:-300000}" XQC_EVAL_SEEDS="${XQC_EVAL_SEEDS:-3}"
export LLMGE_MIGRATION_GEN="${LLMGE_MIGRATION_GEN:-0}"
{
    echo "# launch_stage3 $(date '+%F %T') commit $(git -C "$MULTIAUX_REPO" rev-parse HEAD)"
    printf '%s=%q\n' TOTAL "$TOTAL" LIBRARY_SOURCE "$LIBRARY" \
        LIBRARY_SHA256 "$(sha256sum "$FROZEN" | cut -d' ' -f1)" STAGE2_REPORT "$STAGE2_REPORT" \
        FORCE_STAGE3 "${FORCE_STAGE3:-0}"
    env | grep -E '^(LLMGE|XQC)_|^USE_LLM_EMITTERS=' | sort
} >> "$RUN_DIR/multiaux_stage3.env"

OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT
bash "$MULTIAUX_REPO/scripts/llmge_chain.sh" "$RUN_NAME" "$N_SERVER" "$N_CONTROLLER" ${CTIME:+"$CTIME"} | tee "$OUT"
grep -E '^(servers|controllers):' "$OUT" | while read -r line; do
    ma_record_job "$MULTIAUX_ROOT/stage3" "-" "$RUN_NAME $line"
done
echo "[stage3] run dir $RUN_DIR; settings in $RUN_DIR/multiaux_stage3.env"
