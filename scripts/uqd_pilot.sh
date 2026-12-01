#!/bin/bash
# UQD pilot: one controller chain per preset (scripts/llmge_chain.sh, SERVER_JOBS=0),
# all using an already-running LLM server (default: Shazeb's shared server).
#
#   scripts/uqd_pilot.sh            # dry run: print every run's settings and command
#   scripts/uqd_pilot.sh --submit   # queue the controller chains
#   PILOT_EXTEND=N scripts/uqd_pilot.sh [--submit]
#                                   # add N more controllers to each run, each starting
#                                   # after the run's current last controller (afterany)
#
# Settings below; each is overridable from the environment.
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

PRESETS="${PILOT_PRESETS:-legacy_baseline controlled_baseline controlled_archive_sampling exp_me_retrain_topup}"
PILOT="${PILOT_NAME:-uqd_pilot1}"
CONTROLLERS_PER_RUN="${PILOT_CONTROLLERS:-2}"       # 18 h ice-cpu jobs, each resumes the last
SHARED_HOSTNAME_FILE="${PILOT_HOSTNAME_FILE:-/storage/ice1/0/9/swani8/llmge-shared/hostname.log}"
SHARED_PORT="${PILOT_PORT:-8742}"
BAD_NODES="$(sed -n 's/^BAD_NODES="\([^"]*\)".*/\1/p' scripts/tiered_run.sh)"   # the team's list

# --- what every run shares ----------------------------------------------------
export LLMGE_HOSTNAME_FILE="$SHARED_HOSTNAME_FILE" LLMGE_PORT="$SHARED_PORT"
export LLMGE_POP_SIZE="${LLMGE_POP_SIZE:-3}"           # genes per generation (and generation 0)
export LLMGE_NUM_GENERATIONS="${LLMGE_NUM_GENERATIONS:-3}"   # generations 0, 1, 2
export MUJOCO_EVAL_TIMESTEPS="${MUJOCO_EVAL_TIMESTEPS:-100000}"
export LLMGE_MIGRATION_GEN=0                           # one island, no migration stops
export MUJOCO_RUN_SEED="${MUJOCO_RUN_SEED:-0}"
# Same search for every preset: uniform parent selection, no successful-evals budget
# (legacy_baseline would otherwise run open-ended: MAX_SUCCESSFUL_EVALS = 2000 genes).
export USE_LLM_EMITTERS=0 MUJOCO_TOTAL_TIMESTEPS=0
# Gene jobs: any GPU (H100/H200 queues ran 4.5 h+), team's bad nodes excluded.
export LLMGE_GENE_TIME="${LLMGE_GENE_TIME:-2:00:00}"
export LLMGE_EVAL_NO_PROGRESS_TIMEOUT_SECONDS=$(( 2 * 3600 + 1800 ))  # > wall time; counts from job start
export LLMGE_EXCLUDE_NODES="$BAD_NODES" GENE_SBATCH_FLAGS="--exclude=$BAD_NODES"
# Gene jobs ask for -c 12; uncapped, torch starts one thread per node core. sbatch passes
# this environment on to the controller and from there to every gene job.
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
export LLM_SERVER_READY_TIMEOUT="${LLM_SERVER_READY_TIMEOUT:-28800}"

SUBMIT=0; [ "${1:-}" = "--submit" ] && SUBMIT=1
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "uncommitted changes: commit first so every run records a clean commit" >&2
    [ "$SUBMIT" = 1 ] && exit 1
fi
if ! [ -r "$LLMGE_HOSTNAME_FILE" ]; then echo "WARNING: $LLMGE_HOSTNAME_FILE not readable" >&2; fi
HOST="$(cat "$LLMGE_HOSTNAME_FILE" 2>/dev/null || true)"
CODE="$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://$HOST:$LLMGE_PORT/" || true)"
echo "LLM server: $HOST:$LLMGE_PORT -> HTTP $CODE"
echo "commit $(git rev-parse --short HEAD); pop $LLMGE_POP_SIZE x $LLMGE_NUM_GENERATIONS generations;" \
     "$MUJOCO_EVAL_TIMESTEPS timesteps; gene jobs $LLMGE_GENE_TIME; $CONTROLLERS_PER_RUN controllers per run"
echo "shared: $(env | grep -E '^(LLMGE|MUJOCO|USE_LLM|GENE_SBATCH|OMP)_' | grep -v UQD | sort | tr '\n' ' ')"

for preset in $PRESETS; do
    run="${PILOT}_${preset}"
    # Each run validates its preset and run options before anything is queued.
    MUJOCO_UQD_PRESET="$preset" python3 - <<'EOF' || exit 1
import os, sys
sys.path.insert(0, "src/cfg")
import run_options, uqd_presets as u
cfg = u.resolve_uqd_config(os.environ["MUJOCO_UQD_PRESET"], "", population_size=int(os.environ["LLMGE_POP_SIZE"]))
u.check_engine_run_options(cfg, seed=run_options.SEED, robot=run_options.ROBOT, use_vlm=run_options.USE_VLM,
    sliding_boundaries=run_options.SLIDING_BOUNDARIES, pareto_front_per_cell=run_options.PARETO_FRONT_PER_CELL,
    genes_per_job=int(os.getenv("LLMGE_GENES_PER_JOB", "1")), use_llm_emitters=run_options.USE_LLM_EMITTERS,
    emitters_set_explicitly=True, max_successful_evals=0, total_timesteps_set_explicitly=True)
EOF
    echo
    echo "== $run"
    echo "   MUJOCO_UQD_PRESET=$preset MUJOCO_UQD_RUN_DIR=$PWD/$run/uqd"
    if [ -n "${PILOT_EXTEND:-}" ]; then
        last=$(grep '^controllers:' "$run/chain_jobs.txt" | tail -1 | awk '{print $NF}')
        [ -n "$last" ] || { echo "no controllers recorded in $run/chain_jobs.txt" >&2; exit 1; }
        prev="$last"; ids=""
        for _ in $(seq 1 "$PILOT_EXTEND"); do
            cmd=(sbatch --parsable --exclude="$BAD_NODES" --dependency="afterany:$prev" -p ice-cpu -t 18:00:00 run.sh)
            if [ "$SUBMIT" = 1 ]; then
                prev=$(MUJOCO_UQD_PRESET="$preset" MUJOCO_UQD_RUN_DIR="$PWD/$run/uqd" LLMGE_RUN="$run" "${cmd[@]}")
                prev="${prev%%;*}"; ids="$ids $prev"
            else
                echo "   MUJOCO_UQD_PRESET=$preset MUJOCO_UQD_RUN_DIR=$PWD/$run/uqd LLMGE_RUN=$run ${cmd[*]}"
                prev="<new id>"
            fi
        done
        if [ "$SUBMIT" = 1 ]; then
            { echo "# $(date -Is) extended, commit $(git rev-parse --short HEAD)"; echo "controllers:$ids"; } >> "$run/chain_jobs.txt"
            echo "   added controllers:$ids (after $last)"
        fi
        continue
    fi
    echo "   scripts/llmge_chain.sh $run 0 $CONTROLLERS_PER_RUN 18:00:00"
    if [ "$SUBMIT" = 1 ]; then
        MUJOCO_UQD_PRESET="$preset" MUJOCO_UQD_RUN_DIR="$PWD/$run/uqd" \
            scripts/llmge_chain.sh "$run" 0 "$CONTROLLERS_PER_RUN" 18:00:00
    fi
done
[ "$SUBMIT" = 1 ] || echo -e "\ndry run: nothing queued. Re-run with --submit to queue."
