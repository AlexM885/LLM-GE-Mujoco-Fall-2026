#!/usr/bin/env bash
# One-shot launcher for the agentic_loop experiment on PACE-ICE.
#
# Submits a single self-contained Slurm job (or a chained sequence via CHAIN=N)
# that starts the LLM server, waits for it to finish loading, runs the
# agentic_loop controller on the SAME server/node, plots results, and writes all
# results, genes, evals, and Slurm .out/.err logs into one run folder.
#
# Usage:
#   bash agentic_loop/start_experiment.sh [RUN_NAME] [CONDITION] [WALL_TIME]
#
# Examples:
#   bash agentic_loop/start_experiment.sh
#   bash agentic_loop/start_experiment.sh walker_agentic single_island 08:00:00
#   CHAIN=2 bash agentic_loop/start_experiment.sh long_run single_island 08:00:00
#   AGENTIC_LOOP_EVAL_MODE=local bash agentic_loop/start_experiment.sh local_eval single_island
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_NAME="${1:-agentic_$(date -u +%Y%m%dT%H%M%SZ)}"
CONDITION="${2:-single_island}"
WALL_TIME="${3:-08:00:00}"
CHAIN="${CHAIN:-1}"
CONFIG="${CONFIG:-$REPO_ROOT/agentic_loop/config.yaml}"

if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Invalid RUN_NAME: '$RUN_NAME' (use letters, digits, ., _, -)" >&2
    exit 1
fi
if [[ ! "$CHAIN" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid CHAIN: '$CHAIN' (must be a positive integer)" >&2
    exit 1
fi

if [[ -x .venv/bin/python ]]; then
    PY_CMD=(.venv/bin/python)
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run python)
elif command -v python3 >/dev/null 2>&1; then
    PY_CMD=(python3)
else
    echo "No Python interpreter found (.venv/bin/python, uv, or python3)." >&2
    exit 1
fi

# Validate config + condition upfront before touching the Slurm queue
"${PY_CMD[@]}" -c '
import sys
from agentic_loop.config import load_config
load_config(sys.argv[1], condition=sys.argv[2])
' "$CONFIG" "$CONDITION"

BASE_RUN_NAME="$RUN_NAME"
RUN_DIR="$REPO_ROOT/agentic_loop/runs/$CONDITION/$RUN_NAME"
if [[ -e "$RUN_DIR" ]]; then
    SUFFIX=2
    while [[ -e "$REPO_ROOT/agentic_loop/runs/$CONDITION/${BASE_RUN_NAME}_${SUFFIX}" ]]; do
        SUFFIX=$((SUFFIX + 1))
    done
    RUN_NAME="${BASE_RUN_NAME}_${SUFFIX}"
    RUN_DIR="$REPO_ROOT/agentic_loop/runs/$CONDITION/$RUN_NAME"
    echo "Run folder '$BASE_RUN_NAME' already exists; using '$RUN_NAME' instead."
fi
SLURM_LOG_DIR="$RUN_DIR/slurm_logs"
mkdir -p "$SLURM_LOG_DIR"

# Deterministic port per run so concurrent runs never clash
if [[ -z "${LLMGE_PORT:-}" ]]; then
    LLMGE_PORT=$(( 8200 + $(printf '%s' "$RUN_NAME" | cksum | cut -d' ' -f1) % 700 ))
fi

BAD_NODES="${LLMGE_EXCLUDE_NODES:-atl1-1-03-014-16-0,atl1-1-03-011-3-0,atl1-1-03-010-25-0}"
EXTRA_SBATCH=()
if [[ -n "${SBATCH_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_SBATCH=($SBATCH_FLAGS)
fi

export CONFIG CONDITION LLMGE_PORT
export AGENTIC_LOOP_RUN_DIRECTORY="$RUN_DIR"
export AGENTIC_LOOP_RESUME_DIRECTORY=""
export LLMGE_HOSTNAME_FILE="$RUN_DIR/hostname.log"
export LLMGE_EXCLUDE_NODES="$BAD_NODES"
if [[ -z "${AGENTIC_LOOP_EVAL_MODE:-}" ]]; then
    export AGENTIC_LOOP_EVAL_MODE="slurm"
fi

# Record launch metadata in the run folder
{
    echo "run_name=$RUN_NAME"
    echo "condition=$CONDITION"
    echo "config=$CONFIG"
    echo "wall_time=$WALL_TIME"
    echo "chain=$CHAIN"
    echo "port=$LLMGE_PORT"
    echo "eval_mode=$AGENTIC_LOOP_EVAL_MODE"
    echo "submitted_at=$(date -Is 2>/dev/null || date)"
    echo "git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$RUN_DIR/run_info.txt"

JOB_IDS=()
PREV_JOB=""
for idx in $(seq 1 "$CHAIN"); do
    DEP_ARGS=()
    if [[ -n "$PREV_JOB" ]]; then
        DEP_ARGS=(--dependency="afterany:$PREV_JOB")
    fi
    JOB_OUT=$(sbatch --parsable \
        --job-name="ag-${RUN_NAME:0:12}" \
        --time="$WALL_TIME" \
        --exclude="$BAD_NODES" \
        --output="$SLURM_LOG_DIR/main-%j.out" \
        --error="$SLURM_LOG_DIR/main-%j.err" \
        "${DEP_ARGS[@]}" \
        "${EXTRA_SBATCH[@]}" \
        --export=ALL \
        "$REPO_ROOT/agentic_loop/run_all.sbatch")
    JOB_ID="${JOB_OUT%%;*}"
    JOB_IDS+=("$JOB_ID")
    PREV_JOB="$JOB_ID"
    echo "Submitted part $idx/$CHAIN: Slurm job $JOB_ID"
done

{
    echo "job_ids=${JOB_IDS[*]}"
} >> "$RUN_DIR/run_info.txt"

echo
echo "=== Launched Agentic Experiment ==="
echo "Run folder   : $RUN_DIR"
echo "Slurm logs   : $SLURM_LOG_DIR (stdout: main-<jobid>.out, stderr: main-<jobid>.err)"
echo "Server logs  : $SLURM_LOG_DIR/llm_server_<jobid>.out & .err"
echo "Gene logs    : $SLURM_LOG_DIR/eval_<candidate_id>-<jobid>.out & .err"
echo "Results/plot : $RUN_DIR/run.json, $RUN_DIR/summary.txt, $RUN_DIR/fitness.png"
echo "Monitor      : squeue -u $USER"
echo "Cancel       : scancel ${JOB_IDS[*]}"
