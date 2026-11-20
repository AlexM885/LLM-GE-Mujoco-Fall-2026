#!/bin/bash
# Repair test (scripts/multiaux/VLMLOOP.md, "Repair test"): mutate every broken
# parent once per arm and draw with the loop's own operator (src/llm_mutation.py,
# gene scope, through the LLM spool), then train the children of TRAIN_ARMS.
#
#   TEST_NAME=repair [ARMS="N S C V"] [TRAIN_ARMS="N S C V"] [DRAW_FROM=0] [DRAW_TO=3] \
#   [TRAIN_DRAWS=2] [BROKEN_BELOW=2250] [MAX_PARENTS=10] [CHILD_PREFIX=rc] \
#       sbatch --export=ALL scripts/multiaux/repairtest.sbatch
#
# Parents: the genes of $TEST/faults.tsv (make_faults.py) that were trained
# (repair_parents.sbatch) and score below BROKEN_BELOW; a parent with no result
# is left out. At most MAX_PARENTS, taking first one parent per fault (the
# lower-scoring base), then the rest in fault order. The choice is written to
# $TEST/parents.tsv (gene, fault, score) on the first run and reused after.
#
# Arms differ only in the evidence block of the mutation prompt:
#   N  none
#   S  the parent's score and the default's score            (LLMGE_EVIDENCE_PARTS=default)
#   C  S + every seed's evaluation returns as numbers        (default,table)
#   P  S + the learning-curve plot                           (default,plot)
#   F  S + the frames of the best and the worst seed         (default,frames)
#   V  S + plot + frames                                     (default,plot,frames)
# Draw d of parent i uses stock template ((i + 2 d) mod 4) + 1 and focus number
# (i + 3 d) mod 6 in every arm. Child ids: <prefix><arm><i, 2 digits>d<d>.
# Everything goes to $TEST: children.tsv (arm, parent, draw, template, child,
# written, focus), logs/<child>.log, evals.tsv (child, gene trained for it),
# jobs.txt. Children with the same settings train once. Rerunning skips
# children that already have a line and jobs already submitted. The sidecar
# (scripts/multiaux/llm_sidecar.py) must be running.
#SBATCH --job-name=ma-repair
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 16:00:00
#SBATCH --output=multiaux-%x-%j.out
set -uo pipefail
MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
cd "$MULTIAUX_REPO" || exit 1
TEST="$MULTIAUX_ROOT/vlmloop/${TEST_NAME:-repair}"
PREFIX="${CHILD_PREFIX:-rc}"
ARMS="${ARMS:-N S C V}"; TRAIN_ARMS="${TRAIN_ARMS:-N S C V}"
DRAW_FROM="${DRAW_FROM:-0}"; DRAW_TO="${DRAW_TO:-3}"; TRAIN_DRAWS="${TRAIN_DRAWS:-2}"
BROKEN_BELOW="${BROKEN_BELOW:-2250}"; MAX_PARENTS="${MAX_PARENTS:-10}"
MODELS=sota/XQC/llmge/models
RESULTS=sota/XQC/llmge/results
[ -f "$TEST/faults.tsv" ] || { echo "no $TEST/faults.tsv (make_faults.py)" >&2; exit 1; }
mkdir -p "$TEST/logs" "$TEST/templates" run_job_outputs/evaluation
command -v module >/dev/null 2>&1 && module load uv 2>/dev/null
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-${SLURM_JOB_ID:-$$}"; mkdir -p "$UV_CACHE_DIR"

# The loop's settings (launch_vlmloop.sh); the arm sets the evidence.
export LLMGE_ROBOT=walker2d LLMGE_SEED=xqc LLMGE_USE_VLM=0 LLMGE_MULTI_AUX=0 USE_LLM_EMITTERS=0 \
       LLMGE_LLM_SPOOL="${LLMGE_LLM_SPOOL:-$MULTIAUX_ROOT/spool}" LLMGE_MUTATION_SCOPE=gene LLMGE_GENE_CAPTURE=1 \
       LLMGE_EVIDENCE_REFERENCE="${LLMGE_EVIDENCE_REFERENCE:-seedref}" \
       XQC_EVAL_TIMESTEPS="${XQC_EVAL_TIMESTEPS:-100000}" XQC_EVAL_SEEDS="${XQC_EVAL_SEEDS:-10}" \
       XQC_GENE_EVAL_INTERVAL="${XQC_GENE_EVAL_INTERVAL:-12500}" MUJOCO_EVAL_EPISODES=10
unset LLMGE_EVIDENCE_BELOW

if [ ! -s "$TEST/parents.tsv" ]; then
    python3 - "$TEST" "$RESULTS" "$BROKEN_BELOW" "$MAX_PARENTS" <<'PY' > "$TEST/parents.tsv.tmp" || exit 1
import csv, os, sys
test, results, below, cap = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
rows = []
for order, line in enumerate(open(os.path.join(test, "faults.tsv"))):
    gene, letter, base, fault = line.rstrip("\n").split("\t")[:4]
    try:
        with open(os.path.join(results, f"{gene}_results.csv"), newline="") as f:
            score = float(next(csv.DictReader(f))["mean_reward"])
    except (OSError, StopIteration, KeyError, ValueError):
        print(f"[repair] {gene} ({fault}): no result, left out", file=sys.stderr)
        continue
    if score <= -999998 or score >= below:
        print(f"[repair] {gene} ({fault}): score {score:.0f}, not a broken parent", file=sys.stderr)
        continue
    rows.append((fault, score, gene, order))
first, rest, seen = [], [], set()
for fault, score, gene, order in sorted(rows, key=lambda r: (r[0], r[1])):
    (rest if fault in seen else first).append((order, gene, fault, score))
    seen.add(fault)
chosen = sorted(first)[:cap]
chosen += sorted(rest)[:max(0, cap - len(chosen))]
for order, gene, fault, score in sorted(chosen):
    print(f"{gene}\t{fault}\t{score:.1f}")
PY
    mv "$TEST/parents.tsv.tmp" "$TEST/parents.tsv"
fi
mapfile -t PARENTS < <(cut -f1 "$TEST/parents.tsv")
echo "[repair] ${#PARENTS[@]} broken parents: ${PARENTS[*]}"
[ "${#PARENTS[@]}" -gt 0 ] || { echo "[repair] no broken parent" >&2; exit 1; }
touch "$TEST/children.tsv"

mutate() {  # arm parent index draw
    local arm="$1" parent="$2" i="$3" d="$4" child tno tfile evidence parts
    case "$arm" in
        N) evidence=none; parts="" ;;
        S) evidence=vlm; parts=default ;;
        C) evidence=vlm; parts=default,table ;;
        P) evidence=vlm; parts=default,plot ;;
        F) evidence=vlm; parts=default,frames ;;
        V) evidence=vlm; parts=default,plot,frames ;;
        *) echo "[repair] unknown arm $arm" >&2; return 1 ;;
    esac
    child=$(printf '%s%s%02dd%d' "$PREFIX" "$arm" "$i" "$d")
    grep -q "$(printf '\t')$child$(printf '\t')" "$TEST/children.tsv" && return 0
    tno=$(( (i + 2 * d) % 4 + 1 ))
    local foci=(network_size network_structure learning_rates update_rules exploration replay)
    local focus="${foci[$(( (i + 3 * d) % ${#foci[@]} ))]}"
    tfile="$TEST/templates/$child.txt"
    { cat "templates/Mujoco/XQC/$tno.txt"; echo; cat templates/Mujoco/XQC_ConstantRules_gene.txt; } > "$tfile"
    rm -f "$MODELS/network_$child.py"
    LLMGE_MUTATION_EVIDENCE="$evidence" LLMGE_EVIDENCE_PARTS="$parts" LLMGE_MUTATION_FOCUS="$focus" \
    LLMGE_RUN="${TEST_NAME:-repair}" uv run python src/llm_mutation.py \
        "$MODELS/network_$parent.py" "$MODELS/network_$child.py" "$tfile" --top_p 0.1 --temperature 0.2 \
        --apply_quality_control False --llm_model llama3 > "$TEST/logs/$child.log" 2>&1
    local written=0; [ -f "$MODELS/network_$child.py" ] && written=1
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$arm" "$parent" "$d" "$tno" "$child" "$written" "$focus" >> "$TEST/children.tsv"
    echo "[repair] $child ($arm, parent $parent, draw $d, template $tno, focus $focus): written=$written"
}

for (( d = DRAW_FROM; d <= DRAW_TO; d++ )); do
    for i in "${!PARENTS[@]}"; do
        for arm in $ARMS; do
            mutate "$arm" "${PARENTS[$i]}" "$i" "$d" &
            while [ "$(jobs -rp | wc -l)" -ge 6 ]; do sleep 2; done
        done
    done
done
wait

# One training job per distinct child configuration among the arms and draws that are trained.
python3 - "$TEST" "$MODELS" "$TRAIN_ARMS" "$TRAIN_DRAWS" <<'PY' > "$TEST/to_train.txt"
import ast, json, os, sys
test, models, arms, draws = sys.argv[1], sys.argv[2], sys.argv[3].split(), int(sys.argv[4])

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
# Parents are in the map too: a child that equals a trained gene needs no job.
for line in open(os.path.join(test, "parents.tsv")):
    gene = line.split("\t")[0]
    first.setdefault(settings(gene), gene)
for arm, parent, draw, tno, child, written in sorted((r[:6] for r in rows), key=lambda r: (r[1], int(r[2]), r[0])):
    if written != "1":
        evals[child] = ""
        continue
    key = settings(child)
    if arm in arms and int(draw) < draws:
        evals[child] = first.setdefault(key, child)
    else:
        evals[child] = first.get(key, "")
with open(os.path.join(test, "evals.tsv"), "w") as f:
    for child, eval_id in sorted(evals.items()):
        f.write(f"{child}\t{eval_id}\n")
parents = {line.split("\t")[0] for line in open(os.path.join(test, "parents.tsv"))}
print("\n".join(sorted(set(v for v in evals.values() if v) - parents)))
PY
echo "[repair] $(grep -c . "$TEST/to_train.txt") distinct children to train"
touch "$TEST/jobs.txt"
while read -r gene; do
    [ -n "$gene" ] || continue
    grep -q " $gene\$" "$TEST/jobs.txt" && continue
    [ -f "$RESULTS/${gene}_results.csv" ] && continue
    # The account may hold 50 submitted jobs: wait for room.
    while [ "$(squeue -u "$USER" -h 2>/dev/null | wc -l)" -ge "${MAX_QUEUED:-44}" ]; do sleep 120; done
    id=$(GENE_ID="$gene" TIMESTEPS="$XQC_EVAL_TIMESTEPS" NUM_SEEDS="$XQC_EVAL_SEEDS" \
         sbatch --parsable --export=ALL -t "${LLMGE_GENE_TIME:-2:30:00}" \
                ${LLMGE_GENE_CONSTRAINT:+-C "$LLMGE_GENE_CONSTRAINT"} -c "${LLMGE_GENE_CPUS:-4}" \
                scripts/multiaux/gene_eval.sbatch) \
        && echo "$id $gene" >> "$TEST/jobs.txt" || echo "[repair] sbatch failed for $gene"
    sleep 1
done < "$TEST/to_train.txt"
echo "[repair] submitted: $(wc -l < "$TEST/jobs.txt") jobs in $TEST/jobs.txt"
