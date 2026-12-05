Neel's VLM repair check: 28 XQC genes to train (Walker2d-v5, 100k steps x 10 seeds each, no LLM, no VLM calls).
They are the fixes an open VLM (Llama 4 Maverick) wrote for 10 deliberately broken genes, with and without seeing
the broken gene's learning curve and rollout frames. Needs only a team checkout with the XQC venv (as for the
tiered runs) and about 28 GPU-hours of jobs (1-3 h each).

1. cd ~/scratch/llmge          (your checkout)
2. bash <bundle>/run.sh        (copies the 28 gene files into sota/XQC/llmge/models and submits 28 jobs)
3. when squeue shows no evaluateGene jobs: bash <bundle>/run.sh collect, and send repair_check_results.tar.gz to Neel.

The gene files are named network_mv*.py, so they cannot clash with the tiered runs' genes.
