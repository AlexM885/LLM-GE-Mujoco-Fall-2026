#!/bin/bash
#SBATCH --job-name=LLM_Island
#SBATCH -t 10-00:00
#SBATCH -n 32
#SBATCH -N 1
#SBATCH -G 1
#SBATCH --mem 80G
# Forward the original entry point to its subsystem folder.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_DIR="${LLMGE_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
  REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
exec bash "$REPO_DIR/scripts/cluster/icehammer_run.sh" "$@"
