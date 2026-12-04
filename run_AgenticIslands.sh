#!/bin/bash
#SBATCH --job-name=agentic-islands
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH -C "A100-40GB|A100-80GB|H100|V100-16GB|V100-32GB|RTX6000|A40|L40S"
#SBATCH --mem-per-gpu 16G
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --output=slurm-agentic-islands-%j.out

# Forward existing launch commands to the grouped Slurm script.
set -euo pipefail
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  SCRIPT_DIR="${LLMGE_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
exec bash "$SCRIPT_DIR/scripts/islands/run_AgenticIslands.sh" "$@"
