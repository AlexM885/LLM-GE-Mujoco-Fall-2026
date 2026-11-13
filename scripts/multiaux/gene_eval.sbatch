#!/bin/bash
# Train and evaluate one XQC gene exactly as the LLM-GE controller's gene job
# does (slurm-config/slurm_config.yaml python_bash_script + EVAL_RUNLINE of
# src/cfg/constants_Mujoco.py), for genes written outside a run: the one-step
# operator test of scripts/multiaux/VLMLOOP.md and its fresh-seed re-evaluations.
#
#   GENE_ID=<id> [TIMESTEPS=100000] [NUM_SEEDS=10] [SEED=0] [EVAL_EPISODES=10] \
#       sbatch --export=ALL -t 2:00:00 scripts/multiaux/gene_eval.sbatch
#
# The gene is sota/XQC/llmge/models/network_<id>.py; the result is
# sota/XQC/llmge/results/<id>_results.csv and the run directory
# $XQC_RUNS/llmge/<id>/ (with capture/ when LLMGE_GENE_CAPTURE=1). Submit from
# the repo root. SEED is the first training seed (seeds SEED..SEED+NUM_SEEDS-1).
#SBATCH --job-name=evaluateGene
#SBATCH -p ice-gpu
#SBATCH -C nvidia-gpu
#SBATCH -t 2:00:00
#SBATCH --gres=gpu:1
#SBATCH -G 1
#SBATCH --mem 16G
#SBATCH -c 12
#SBATCH -N 1
#SBATCH --output=run_job_outputs/evaluation/slurm-%j.out
echo "Launching Python Evaluation (gene_eval.sbatch) for ${GENE_ID:?GENE_ID is required}"
hostname
cd "$SLURM_SUBMIT_DIR" || exit 1
module load cuda
module load uv
export CUDA_VISIBLE_DEVICES=0
unset VIRTUAL_ENV
export XQC_REPO=$PWD && source sota/XQC/pace/env.sh && python sota/XQC/train_xqc_gene.py \
    -network "models.network_${GENE_ID}" -env "${ENV_ID:-Walker2d-v5}" \
    -timesteps "${TIMESTEPS:-100000}" -num_seeds "${NUM_SEEDS:-10}" -seed "${SEED:-0}" \
    -eval_episodes "${EVAL_EPISODES:-10}"
