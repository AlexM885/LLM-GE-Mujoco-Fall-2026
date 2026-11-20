#!/bin/bash
# Repair test, step 1 (scripts/multiaux/VLMLOOP.md, "Repair test"): write the
# broken parents (make_faults.py) and submit one training job for each, with
# the capture that the evidence needs; then queue the test itself
# (repairtest.sbatch) to start when those jobs have ended.
#
#   TEST_NAME=repair BASES="A=<gene id> B=<gene id>" [FAULTS=name,name] [PARENT_PREFIX=rf] \
#       sbatch --export=ALL scripts/multiaux/repair_parents.sbatch
#
# Writes $MULTIAUX_ROOT/vlmloop/$TEST_NAME/{faults.tsv,parent_jobs.txt,test_job.txt}.
# Rerunning submits only parents with neither a result nor a job.
#SBATCH --job-name=ma-repair-parents
#SBATCH -p ice-cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0:30:00
#SBATCH --output=multiaux-%x-%j.out
set -uo pipefail
MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
cd "$MULTIAUX_REPO" || exit 1
: "${BASES:?BASES (\"A=<gene id> B=<gene id>\") is required}"
TEST="$MULTIAUX_ROOT/vlmloop/${TEST_NAME:-repair}"
mkdir -p "$TEST" run_job_outputs/evaluation
base_args=(); for b in $BASES; do base_args+=(--base "$b"); done
python3 scripts/multiaux/make_faults.py --models sota/XQC/llmge/models --out "$TEST" \
    --prefix "${PARENT_PREFIX:-rf}" ${FAULTS:+--faults "$FAULTS"} "${base_args[@]}" || exit 1

export LLMGE_GENE_CAPTURE=1 XQC_GENE_EVAL_INTERVAL="${XQC_GENE_EVAL_INTERVAL:-12500}" MUJOCO_EVAL_EPISODES=10
touch "$TEST/parent_jobs.txt"
while IFS=$'\t' read -r gene _; do
    [ -n "$gene" ] || continue
    grep -q " $gene\$" "$TEST/parent_jobs.txt" && continue
    [ -f "sota/XQC/llmge/results/${gene}_results.csv" ] && continue
    id=$(GENE_ID="$gene" TIMESTEPS="${XQC_EVAL_TIMESTEPS:-100000}" NUM_SEEDS="${XQC_EVAL_SEEDS:-10}" \
         sbatch --parsable --export=ALL -t "${LLMGE_GENE_TIME:-2:30:00}" -c "${LLMGE_GENE_CPUS:-4}" \
                scripts/multiaux/gene_eval.sbatch) \
        && echo "$id $gene" >> "$TEST/parent_jobs.txt" || echo "[repair] sbatch failed for $gene"
    sleep 1
done < "$TEST/faults.tsv"
echo "[repair] parent jobs: $(wc -l < "$TEST/parent_jobs.txt")"

if [ ! -s "$TEST/test_job.txt" ]; then
    dep=$(cut -d' ' -f1 "$TEST/parent_jobs.txt" | paste -sd: -)
    sbatch --parsable --export=ALL ${dep:+--dependency=afterany:$dep} scripts/multiaux/repairtest.sbatch \
        > "$TEST/test_job.txt" && echo "[repair] test job $(cat "$TEST/test_job.txt") waits for the parents"
fi
