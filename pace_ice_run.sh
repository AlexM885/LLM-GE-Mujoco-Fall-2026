#!/bin/bash
#SBATCH --job-name=llm_opt
#SBATCH -t 16:00:00              		# Runtime in D-HH:MM
#SBATCH --mem 16G
#SBATCH -c 4                          # number of CPU cores
#SBATCH -N 1
# Forward the original entry point to its subsystem folder.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_DIR="${LLMGE_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
  REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
exec bash "$REPO_DIR/scripts/cluster/pace_ice_run.sh" "$@"
