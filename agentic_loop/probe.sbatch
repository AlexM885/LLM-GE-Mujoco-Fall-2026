#!/usr/bin/env bash
set -euo pipefail

: "${CONFIG:?launch with CONFIG set}"
: "${CONDITION:?launch with CONDITION set}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if command -v module >/dev/null 2>&1; then
    module load uv 2>/dev/null || true
fi

if [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -m agentic_loop.run --check-server
elif command -v uv >/dev/null 2>&1; then
    exec uv run python -m agentic_loop.run --check-server
else
    exec python3 -m agentic_loop.run --check-server
fi
