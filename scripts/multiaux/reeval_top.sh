#!/bin/bash
# Retrain genes on fresh seeds (scripts/multiaux/VLMLOOP.md, read-out 3).
#
#   scripts/multiaux/reeval_top.sh GENE_ID...
#
# Each gene is copied to <GENE_ID>R and trained like a gene of the loop
# (gene_eval.sbatch: 10 seeds, 100,000 steps) on seeds 100-109 instead of 0-9.
# The loop's own score of an elite is the score that won it its cell, so it is
# biased upward in every arm; these are not. A gene that already has an
# <id>R result or a queued job is skipped. Run from the repo root on the
# login node; vlmloop_analyze.py reads the <id>R results.
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
MODELS=sota/XQC/llmge/models
mkdir -p run_job_outputs/evaluation
QUEUED=$(squeue -h -u "$USER" -o "%k" 2>/dev/null || true)
for gene in "$@"; do
    [ -f "$MODELS/network_$gene.py" ] || { echo "no gene file for $gene" >&2; continue; }
    if [ -f "sota/XQC/llmge/results/${gene}R_results.csv" ]; then echo "$gene: already re-evaluated"; continue; fi
    if echo "$QUEUED" | grep -qx "reeval-$gene"; then echo "$gene: already queued"; continue; fi
    cp "$MODELS/network_$gene.py" "$MODELS/network_${gene}R.py"
    id=$(GENE_ID="${gene}R" SEED=100 TIMESTEPS=100000 NUM_SEEDS=10 LLMGE_GENE_CAPTURE=0 XQC_GENE_EVAL_INTERVAL=12500 \
         sbatch --parsable --export=ALL --comment="reeval-$gene" -c 4 -t "${LLMGE_GENE_TIME:-2:30:00}" \
         scripts/multiaux/gene_eval.sbatch)
    echo "$gene: job $id"
    sleep 1
done
