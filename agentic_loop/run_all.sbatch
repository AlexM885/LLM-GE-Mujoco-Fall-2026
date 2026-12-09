#!/bin/bash
#SBATCH --job-name=agentic-all
#SBATCH -t 08:00:00
#SBATCH --nodes=1
#SBATCH -G 2
#SBATCH -C "H200"
#SBATCH --mem=160G
#SBATCH -c 16
# ---------------------------------------------------------------------------
# All-in-one PACE-ICE SLURM job for the agentic_loop experiment:
#   1. Starts the local LLM server (server.py) on this node.
#   2. Waits until the model finishes loading and passes HTTP health check.
#   3. Runs `python -m agentic_loop.run` on this same node/server, routing all
#      results, genes, evals, checkpoints, and Slurm .out/.err logs into RUN_DIR.
#   4. Generates the Reward-vs-ParamCount Pareto plot and summary on completion.
#
# Submitted via: bash agentic_loop/start_experiment.sh [RUN_NAME] [CONDITION]
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

RUN_DIR="${AGENTIC_LOOP_RUN_DIRECTORY:?Set AGENTIC_LOOP_RUN_DIRECTORY (use start_experiment.sh)}"
CONDITION="${CONDITION:-single_island}"
CONFIG="${CONFIG:-$REPO_ROOT/agentic_loop/config.yaml}"
BACKEND="${AGENTIC_LOOP_LLM_BACKEND:-local_server}"
EVAL_MODE="${AGENTIC_LOOP_EVAL_MODE:-slurm}"

mkdir -p "$RUN_DIR/slurm_logs"

if command -v module >/dev/null 2>&1; then
    module load cuda 2>/dev/null || true
    module load uv 2>/dev/null || true
fi

if [[ -x .venv/bin/python ]]; then
    PY_CMD=(.venv/bin/python)
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run python)
else
    PY_CMD=(python3)
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-${SLURM_TMPDIR:-/tmp}}/uv-cache-${SLURM_JOB_ID:-$$}}"
mkdir -p "$UV_CACHE_DIR"
export HF_HOME="${HF_HOME:-/storage/ice-shared/vip-vvk/llm_storage/}"
export PYTHONUNBUFFERED=1

export SERVER_HOSTNAME
SERVER_HOSTNAME="$(hostname)"
export LLMGE_PORT="${LLMGE_PORT:-8169}"
export LLMGE_HOSTNAME_FILE="$RUN_DIR/hostname.log"
export AGENTIC_LOOP_RUN_DIRECTORY="$RUN_DIR"
export AGENTIC_LOOP_HEALTH_RETRY_SECONDS="${AGENTIC_LOOP_HEALTH_RETRY_SECONDS:-1800}"
export CONFIG CONDITION

echo "=== Agentic Loop Job ${SLURM_JOB_ID:-local} on ${SERVER_HOSTNAME} ==="
echo "Run directory : $RUN_DIR"
echo "Condition     : $CONDITION"
echo "LLM backend   : $BACKEND"
echo "Eval mode     : $EVAL_MODE"
echo "Port          : $LLMGE_PORT"
echo "UV cache      : $UV_CACHE_DIR"

SERVER_PID=""
cleanup() {
    local rc=$?
    set +e
    if [[ -f "$RUN_DIR/run.json" ]]; then
        echo "Generating plot and summary in $RUN_DIR..."
        "${PY_CMD[@]}" -m agentic_loop.plot "$RUN_DIR/run.json" \
            --output "$RUN_DIR/fitness.png" \
            --config "$CONFIG" \
            --condition "$CONDITION" 2>&1 || true
        "${PY_CMD[@]}" -c '
import json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
data = json.loads((run_dir / "run.json").read_text())
cands = data.get("candidates", [])
valid = [c for c in cands if c.get("status") == "valid"]
repaired = [c for c in valid if c.get("repaired")]
best = max(valid, key=lambda c: c["fitness"]["mean_reward"], default=None)
cheapest = min(valid, key=lambda c: (c["fitness"]["param_count"] or 10**12, -(c["fitness"]["mean_reward"] or 0)), default=None)
lines = [
    f"condition={data.get(\"condition\")} algo={data.get(\"algo\")} env={data.get(\"environment\")}",
    f"completed={data.get(\"completed\")}",
    f"total_candidates={len(cands)} valid={len(valid)} repaired={len(repaired)} invalid={len(cands)-len(valid)}",
]
if best:
    lines.append(f"best_reward={best[\"candidate_id\"]} reward={best[\"fitness\"][\"mean_reward\"]} params={best[\"fitness\"][\"param_count\"]}")
if cheapest:
    lines.append(f"lowest_param={cheapest[\"candidate_id\"]} params={cheapest[\"fitness\"][\"param_count\"]} reward={cheapest[\"fitness\"][\"mean_reward\"]}")
summary = "\n".join(lines) + "\n"
(run_dir / "summary.txt").write_text(summary)
print(summary)
' "$RUN_DIR" 2>&1 || true
    fi
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping LLM server (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    exit "$rc"
}
trap cleanup EXIT INT TERM

if [[ "$BACKEND" == "local_server" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
    SERVER_OUT="$RUN_DIR/slurm_logs/llm_server_${SLURM_JOB_ID:-local}.out"
    SERVER_ERR="$RUN_DIR/slurm_logs/llm_server_${SLURM_JOB_ID:-local}.err"

    port_busy() { (exec 3<>"/dev/tcp/${SERVER_HOSTNAME}/${LLMGE_PORT}") 2>/dev/null; }
    if port_busy; then
        echo "Port ${LLMGE_PORT} is currently busy on ${SERVER_HOSTNAME}; waiting..."
        while port_busy; do sleep 15; done
    fi

    echo "Starting local LLM server on ${SERVER_HOSTNAME}:${LLMGE_PORT}..."
    echo "LLM server logs: $SERVER_OUT / $SERVER_ERR"
    "${PY_CMD[@]}" -m uvicorn server:app \
        --host "$SERVER_HOSTNAME" \
        --port "$LLMGE_PORT" \
        --workers 1 \
        > "$SERVER_OUT" 2> "$SERVER_ERR" &
    SERVER_PID=$!

    until curl -sf -m 5 -o /dev/null "http://${SERVER_HOSTNAME}:${LLMGE_PORT}/"; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "ERROR: LLM server exited before becoming ready. See $SERVER_ERR:" >&2
            tail -n 60 "$SERVER_ERR" >&2 || true
            exit 1
        fi
        sleep 15
    done
    echo "$SERVER_HOSTNAME" > "$LLMGE_HOSTNAME_FILE"
    echo "LLM server ready at http://${SERVER_HOSTNAME}:${LLMGE_PORT}/"
else
    echo "Mock LLM backend selected; skipping uvicorn startup."
fi

echo "Starting agentic_loop evolution..."
"${PY_CMD[@]}" -m agentic_loop.run --config "$CONFIG" --condition "$CONDITION"
