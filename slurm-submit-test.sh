#!/bin/bash
#SBATCH --job-name=llmge_ci
#SBATCH -t 8:00:00
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mem-per-gpu 16G
#SBATCH --gres=gpu:1
#SBATCH -C "H100|H200"
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
# Forward the original entry point to its subsystem folder.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_DIR="${LLMGE_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
  REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
exec bash "$REPO_DIR/scripts/cluster/slurm-submit-test.sh" "$@"
