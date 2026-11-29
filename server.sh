#!/bin/bash
#SBATCH --job-name=LLMGE01_Server
#SBATCH -t 8:00:00
#SBATCH --nodes=1
#SBATCH -G 2
#SBATCH -C "H200"
#SBATCH --mem 160G
#SBATCH -c 16
#SBATCH --output=run_job_outputs/server/slurm-%j.out
echo "launching LLM Server"

# Optional chained submission count to work around walltime limits
COUNT=${1:-1}

hostname

module load cuda
module load uv

# Make sure CUDA can see all GPUs
export CUDA_VISIBLE_DEVICES=0,1
export UV_CACHE_DIR="${TMPDIR:-${SLURM_TMPDIR:-/tmp}}/uv-cache-${SLURM_JOB_ID:-$$}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"

export SERVER_HOSTNAME=$(hostname)

# LLMGE_HOSTNAME_FILE (same variable the controller reads, src/cfg/constants.py) lets
# other runs share this server: put it where they can read it, e.g. team storage.
HOSTNAME_FILE="${LLMGE_HOSTNAME_FILE:-$(pwd)/hostname.log}"
mkdir -p "$(dirname "$HOSTNAME_FILE")"

# Log the island controller setting for debugging
echo "SUBMIT_ISLAND_CONTROLLER=${SUBMIT_ISLAND_CONTROLLER:-<not set>}"

# Controller submission is opt-in; run.sh starts the requested evolution run.
if [ "${SUBMIT_ISLAND_CONTROLLER:-0}" = "1" ]; then
    # Submit the paired island-controller job from here so the two stay in sync.
    echo "Submitting island controller (count=$COUNT)"
    sbatch island_controller.sbatch "$COUNT" "$SLURM_JOB_ID"
else
    echo "Skipping island controller submission (SUBMIT_ISLAND_CONTROLLER=${SUBMIT_ISLAND_CONTROLLER})"
fi

export LLMGE_PORT="${LLMGE_PORT:-8169}"
# Another of our server jobs can already hold this port on this node: scripts/shared_server.sh
# runs two overlapping chains on one port, and Slurm can put both on the same node. On Nov 21
# the second one failed to bind ("address already in use"), and afterany started the rest of its
# chain on the same node within minutes, so all 6 failed. Wait for the port instead: the other
# server keeps serving, and this one starts as soon as it ends.
port_busy() { (exec 3<>"/dev/tcp/${SERVER_HOSTNAME}/${LLMGE_PORT}") 2>/dev/null; }
if port_busy; then
    echo "Port ${LLMGE_PORT} is already in use on ${SERVER_HOSTNAME} (another server job); waiting for it to free up"
    while port_busy; do sleep 60; done
    echo "Port ${LLMGE_PORT} is free"
fi
echo "Starting LLM server on port ${LLMGE_PORT}"
uv run python -m uvicorn server:app --host "$SERVER_HOSTNAME" --port "$LLMGE_PORT" --workers 1 &
SERVER_PID=$!

# Write the hostname file (controllers and tests find the server through it) only once the
# server answers: loading the model takes ~13 min, and a server that dies on start-up (a bad
# GPU node) must not take the file over from one that is still serving (scripts/shared_server.sh
# overlaps two server chains on one file).
until curl -sf -m 5 -o /dev/null "http://${SERVER_HOSTNAME}:${LLMGE_PORT}/"; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "LLM server exited before it was ready; $HOSTNAME_FILE left unchanged"
        wait "$SERVER_PID"; exit 1
    fi
    sleep 15
done
echo "$SERVER_HOSTNAME" > "$HOSTNAME_FILE"
echo "LLM server ready; wrote hostname to $HOSTNAME_FILE"
wait "$SERVER_PID"
