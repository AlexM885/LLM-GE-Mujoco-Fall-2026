#!/bin/bash
#SBATCH --job-name=Island_controller
#SBATCH -N1 --ntasks-per-node=4
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --output=run_job_outputs/islands/Report_island_controller-%j.out
#SBATCH -C intel
# Forward the original entry point to its subsystem folder.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_DIR="${LLMGE_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
  REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
exec bash "$REPO_DIR/scripts/cluster/island_controller.sbatch" "$@"
