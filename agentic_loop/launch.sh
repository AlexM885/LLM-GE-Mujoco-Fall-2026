#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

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

CONFIG="${1:-$repo_root/agentic_loop/config.yaml}"
CONDITION="${2:-base}"
export CONFIG CONDITION

"${PY_CMD[@]}" -m agentic_loop.config --prepare-slurm
backend="$("${PY_CMD[@]}" -m agentic_loop.config --emit-backend)"
probe_wait="$("${PY_CMD[@]}" -m agentic_loop.config --emit-probe-wait)"
probe_flags_text="$("${PY_CMD[@]}" -m agentic_loop.config --emit-sbatch "$CONDITION" --probe)"
run_flags_text="$("${PY_CMD[@]}" -m agentic_loop.config --emit-sbatch "$CONDITION")"
mapfile -t probe_flags <<< "$probe_flags_text"
mapfile -t run_flags <<< "$run_flags_text"

printf 'Resolved config: %s\nCondition: %s\n' "$CONFIG" "$CONDITION"
printf 'Probe Slurm flags:\n'
printf '  %s\n' "${probe_flags[@]}"
printf 'Run Slurm flags:\n'
printf '  %s\n' "${run_flags[@]}"

if [[ "$backend" == "local_server" ]]; then
    printf 'Submitting local-server connectivity probe (sbatch --wait, timeout %ss)...\n' "$probe_wait"
    if ! timeout "${probe_wait}s" sbatch --wait "${probe_flags[@]}" \
        --export="ALL,CONFIG=${CONFIG},CONDITION=${CONDITION}" \
        "$repo_root/agentic_loop/probe.sbatch"; then
        echo "Connectivity probe failed or timed out after ${probe_wait}s; not submitting the run." >&2
        exit 1
    fi
    printf 'Compute-node LLM connectivity probe passed.\n'
else
    printf 'Mock backend selected; server connectivity probe is not required.\n'
fi

run_job="$(
    sbatch --parsable "${run_flags[@]}" \
        --export="ALL,CONFIG=${CONFIG},CONDITION=${CONDITION}" \
        "$repo_root/agentic_loop/run.sbatch"
)"
printf 'Submitted agentic evolution run: %s\n' "${run_job%%;*}"
