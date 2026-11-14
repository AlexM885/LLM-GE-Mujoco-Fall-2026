#!/bin/bash
# One-step operator test (scripts/multiaux/VLMLOOP.md, step 1): mutate every
# valid generation-0 gene of RUN once per arm and draw with the loop's own
# operator (src/llm_mutation.py, gene scope, through the LLM spool), then submit
# one training job per distinct child (gene_eval.sbatch, the loop's budget).
#
#   RUN=vl_gen0 [DRAW_FROM=0] [DRAW_TO=1] [TEST_NAME=onestep] [CHILD_PREFIX=os] \
#       sbatch --export=ALL scripts/multiaux/onestep.sbatch
#
# Draw d of parent i (parents sorted by id) uses stock template ((i + 2 d) mod 4) + 1
# and focus number (i + 3 d) mod 6 (MUTATION_FOCI of src/llm_mutation.py) in both arms. Child ids: os<T|V><i, 2 digits>d<d>. Everything goes to
# $MULTIAUX_ROOT/vlmloop/onestep/: children.tsv (arm, parent, draw, template,
# child, written, eval_id), logs/<child>.log, jobs.txt. Children with the same
# settings (in any arm) train once: eval_id names the gene that is trained.
# Rerunning skips children that already have a line and jobs already submitted.
# The sidecar (scripts/multiaux/llm_sidecar.py) must be running.
#SBATCH --job-name=ma-onestep
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 3:00:00
#SBATCH --output=multiaux-%x-%j.out
set -uo pipefail
MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
cd "$MULTIAUX_REPO" || exit 1
: "${RUN:?RUN (the generation-0 run) is required}"
DRAW_FROM="${DRAW_FROM:-0}"; DRAW_TO="${DRAW_TO:-1}"
# TEST_NAME / CHILD_PREFIX: a second test (another RUN) needs its own directory and child ids.
TEST="$MULTIAUX_ROOT/vlmloop/${TEST_NAME:-onestep}"
PREFIX="${CHILD_PREFIX:-os}"
MODELS=sota/XQC/llmge/models
mkdir -p "$TEST/logs" "$TEST/templates" run_job_outputs/evaluation
command -v module >/dev/null 2>&1 && module load uv 2>/dev/null
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-${SLURM_JOB_ID:-$$}"; mkdir -p "$UV_CACHE_DIR"

# The loop's settings (launch_vlmloop.sh); the arm sets LLMGE_MUTATION_EVIDENCE.
export LLMGE_ROBOT=walker2d LLMGE_SEED=xqc LLMGE_USE_VLM=0 LLMGE_MULTI_AUX=0 USE_LLM_EMITTERS=0 \
       LLMGE_LLM_SPOOL="${LLMGE_LLM_SPOOL:-$MULTIAUX_ROOT/spool}" LLMGE_MUTATION_SCOPE=gene LLMGE_GENE_CAPTURE=1 \
       XQC_EVAL_TIMESTEPS="${XQC_EVAL_TIMESTEPS:-100000}" XQC_EVAL_SEEDS="${XQC_EVAL_SEEDS:-10}" \
       XQC_GENE_EVAL_INTERVAL="${XQC_GENE_EVAL_INTERVAL:-12500}" MUJOCO_EVAL_EPISODES=10

GENE_LOG="$RUN/island_llama3_Mujoco-XQC/gene_log.csv"
[ -f "$GENE_LOG" ] || { echo "no $GENE_LOG" >&2; exit 1; }
mapfile -t PARENTS < <(awk -F, 'NR > 1 && $1 == 0 && $3 == 1 {print $2}' "$GENE_LOG" | sort)
echo "[onestep] ${#PARENTS[@]} parents from $RUN: ${PARENTS[*]}"
[ "${#PARENTS[@]}" -gt 0 ] || exit 1
touch "$TEST/children.tsv"

mutate() {  # arm parent index draw
    local arm="$1" parent="$2" i="$3" d="$4" letter child tno tfile evidence
    if [ "$arm" = vlm ]; then letter=V; evidence=vlm; else letter=T; evidence=none; fi
    child=$(printf '%s%s%02dd%d' "$PREFIX" "$letter" "$i" "$d")
    grep -q "$(printf '\t')$child$(printf '\t')" "$TEST/children.tsv" && return 0
    tno=$(( (i + 2 * d) % 4 + 1 ))
    local foci=(network_size network_structure learning_rates update_rules exploration replay)
    local focus="${foci[$(( (i + 3 * d) % ${#foci[@]} ))]}"
    tfile="$TEST/templates/$child.txt"
    { cat "templates/Mujoco/XQC/$tno.txt"; echo; cat templates/Mujoco/XQC_ConstantRules_gene.txt; } > "$tfile"
    rm -f "$MODELS/network_$child.py"
    LLMGE_MUTATION_EVIDENCE="$evidence" LLMGE_MUTATION_FOCUS="$focus" LLMGE_RUN="onestep" uv run python src/llm_mutation.py \
        "$MODELS/network_$parent.py" "$MODELS/network_$child.py" "$tfile" --top_p 0.1 --temperature 0.2 \
        --apply_quality_control False --llm_model llama3 > "$TEST/logs/$child.log" 2>&1
    local written=0; [ -f "$MODELS/network_$child.py" ] && written=1
    # One line per child, appended whole (short lines: safe from parallel writers).
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$arm" "$parent" "$d" "$tno" "$child" "$written" "$focus" >> "$TEST/children.tsv"
    echo "[onestep] $child ($arm, parent $parent, draw $d, template $tno, focus $focus): written=$written"
}

for (( d = DRAW_FROM; d <= DRAW_TO; d++ )); do
    for i in "${!PARENTS[@]}"; do
        for arm in text vlm; do
            mutate "$arm" "${PARENTS[$i]}" "$i" "$d" &
            while [ "$(jobs -rp | wc -l)" -ge 6 ]; do sleep 2; done
        done
    done
done
wait

# One training job per distinct child configuration.
python3 - "$TEST" "$MODELS" <<'PY' > "$TEST/to_train.txt"
import ast, json, os, sys
test, models = sys.argv[1], sys.argv[2]

def settings(gene_id):
    tree = ast.parse(open(os.path.join(models, f"network_{gene_id}.py")).read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("get_architecture_kwargs", "get_xqc_kwargs"):
            call = node.body[-1].value
            if isinstance(call, ast.Call):
                out[node.name] = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            else:
                out[node.name] = ast.literal_eval(call)
    return json.dumps(out, sort_keys=True)

rows = [line.rstrip("\n").split("\t") for line in open(os.path.join(test, "children.tsv")) if line.strip()]
first, evals = {}, {}
for arm, parent, draw, tno, child, written in sorted((r[:6] for r in rows), key=lambda r: r[4][3:] + r[4][2]):
    if written != "1":
        evals[child] = ""
        continue
    key = settings(child)
    evals[child] = first.setdefault(key, child)
with open(os.path.join(test, "evals.tsv"), "w") as f:
    for child, eval_id in sorted(evals.items()):
        f.write(f"{child}\t{eval_id}\n")
print("\n".join(sorted(set(v for v in evals.values() if v))))
PY
echo "[onestep] $(wc -l < "$TEST/to_train.txt") distinct children to train"
touch "$TEST/jobs.txt"
while read -r gene; do
    [ -n "$gene" ] || continue
    grep -q " $gene\$" "$TEST/jobs.txt" && continue
    [ -f "sota/XQC/llmge/results/${gene}_results.csv" ] && continue
    id=$(GENE_ID="$gene" TIMESTEPS="$XQC_EVAL_TIMESTEPS" NUM_SEEDS="$XQC_EVAL_SEEDS" \
         sbatch --parsable --export=ALL -t "${LLMGE_GENE_TIME:-2:30:00}" \
                ${LLMGE_GENE_CONSTRAINT:+-C "$LLMGE_GENE_CONSTRAINT"} ${LLMGE_GENE_CPUS:+-c "$LLMGE_GENE_CPUS"} \
                scripts/multiaux/gene_eval.sbatch) \
        && echo "$id $gene" >> "$TEST/jobs.txt" || echo "[onestep] sbatch failed for $gene"
    sleep 1
done < "$TEST/to_train.txt"
echo "[onestep] submitted: $(wc -l < "$TEST/jobs.txt") jobs in $TEST/jobs.txt"
