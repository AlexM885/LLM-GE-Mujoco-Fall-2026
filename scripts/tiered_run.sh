#!/bin/bash
# Launch one tiered-run experiment with the team's fixed settings. Everyone uses
# this script, so every run differs only in its tier and repeat number.
#
#   scripts/tiered_run.sh <tier> <repeat> [--dry-run | --resume]
#
#   tier    control | vlm | emitters | sliding | claude | vlmrepair | repair
#           (repair = control + an open-weight VLM, Llama 4 Maverick, repairing failing parents from
#           their curves and frames; compare it with control. docs/VLM_REPAIR_TIER.md)
#   repeat  1, 2, 3, ...  (sets the run name cap_<tier>_r<repeat> and the training seed)
#
# --dry-run prints the settings and the jobs it would submit, and submits nothing.
# --resume  continues a launched run whose jobs have stopped (e.g. its LLM server went down):
#           it queues a new controller chain that picks up from the run's newest checkpoint.
#           Refused if the fixed settings differ from the run's run_spec.txt.
# How to run, checklist and what to report: docs/TIERED_RUNS.md.
#
# Optional (environment):
#   LLMGE_HOSTNAME_FILE=<file>  use a shared LLM server instead of starting one
#   LLMGE_VLM_HF_HOME=<dir>     Hugging Face cache with google/gemma-3-12b-it (vlm tier only)
#   SERVER_JOBS / CONTROLLER_JOBS  length of the job chains (default 21 x 8 h servers, 10 x 18 h controllers)
#   CONTROLLER_TIME             wall time of each controller job (default 18:00:00)
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

TIER="${1:-}"; REPEAT="${2:-}"; DRY=0; RESUME=0
case "${3:-}" in --dry-run) DRY=1 ;; --resume) RESUME=1 ;; "") ;; *) sed -n '2,20p' "$0"; exit 1 ;; esac
if [[ ! "$TIER" =~ ^(control|vlm|emitters|sliding|claude|vlmrepair|repair)$ ]] || [[ ! "$REPEAT" =~ ^[1-9][0-9]*$ ]]; then
    sed -n '2,22p' "$0"; exit 1
fi

# ---------------------------------------------------------------------------
# FIXED SETTINGS: identical for every tier and repeat. Change only by team
# agreement, in a commit, never on the command line.
# ---------------------------------------------------------------------------
export LLMGE_ROBOT=walker2d                    # Walker2d-v5
export LLMGE_SEED=xqc                          # seed learner: XQC
export XQC_EVAL_TIMESTEPS=300000               # steps per gene (Kendall tau, Nov 14: 300k ranks ~ like 475k)
export XQC_EVAL_SEEDS=3                        # training seeds per gene, averaged into its fitness
export MUJOCO_EVAL_EPISODES=10                 # final evaluation episodes
export LLMGE_POP_SIZE=32                       # genes per generation
export LLMGE_MIGRATION_GEN=0                   # one island, no stops at migration boundaries
export LLMGE_PARETO_FRONT_PER_CELL=0           # 32x32 MAP-Elites, one elite per cell
GENERATIONS=10                                 # compute budget, below
export MUJOCO_TOTAL_TIMESTEPS=$(( GENERATIONS * LLMGE_POP_SIZE * XQC_EVAL_TIMESTEPS * XQC_EVAL_SEEDS ))
export LLMGE_MILESTONE_TIMESTEPS=$(( LLMGE_POP_SIZE * XQC_EVAL_TIMESTEPS * XQC_EVAL_SEEDS ))  # ~1 generation
export LLMGE_XQC_EVAL_INTERVAL=25000           # learning curve (eval.csv) every 25k, same as midterm runs, for Kendall tau
# Gene jobs. PACE caps each user at 32 GPU-hours of *requested* time over running jobs
# (the LLM server holds 16), so the wall time we ask for decides how many genes run at once.
# Timing test (Nov 14, H200): the seed gene trains 300k x 3 seeds in ~24 min alone, and two
# packed on one GPU take ~27 min together. Smoke test (Nov 15): on any GPU, Slurm gave every gene
# job a V100 / RTX 6000 / A40, where a packed pair took 1.1-3 h and 4 of 23 hit a 3 h limit.
# So gene jobs ask for H100 / H200 only. Smoke test 2 (Nov 16, H100/H200): packed pairs took
# 43-53 min in gen 0 and up to 82 min in gen 1, but evolved genes keep growing (uncapped genes
# reached 5-8x the seed's training time in Alex's 500k run), and a pair dies together at the
# wall time. 3 h keeps timeouts from cutting off big genes; runs without their own LLM server
# (shared server) still fit ~10 jobs (20 genes) in 32 GPU-hours at once, more as jobs finish.
export LLMGE_GENES_PER_JOB=2                   # two genes share one GPU job (~1.75x genes per GPU-hour)
export LLMGE_GENE_TIME=3:00:00                 # gene job wall time
# Gene jobs now take any GPU again (no -C here, so the job scripts' own -C nvidia-gpu applies).
export LLMGE_EVAL_NO_PROGRESS_TIMEOUT_SECONDS=$(( 3 * 3600 + 1800 ))  # > gene wall time; counts from job start
export LLMGE_EVAL_MAX_QUEUE_SECONDS=$(( 48 * 3600 ))
export LLMGE_REUSE_DUPLICATES=1                # identical genes reuse a result instead of retraining
export LLMGE_XQC_COST_CAP=2                    # cost-cap: genes over 2x the seed's training cost are shrunk before training (train_xqc_gene.py)
BAD_NODES="atl1-1-03-014-16-0,atl1-1-03-011-3-0,atl1-1-03-010-25-0"  # fail JAX CUDA init (Oct; 010-25-0 on Nov 14)
# ---------------------------------------------------------------------------

# Tier: the only thing that differs between runs.
export USE_LLM_EMITTERS=0 LLMGE_USE_VLM=0 LLMGE_SLIDING_BOUNDARIES=0
case "$TIER" in
    control)  ;;
    vlm)      export LLMGE_USE_VLM=1 ;;
    emitters) export USE_LLM_EMITTERS=1 ;;
    sliding)  export LLMGE_SLIDING_BOUNDARIES=1 ;;
    claude|vlmrepair)
        # LLM = Claude through the request spool (src/llm_utils.py), answered by the relay
        # scripts/llm_relay.py on a machine with the claude CLI. No LLM server job.
        export LLMGE_LLM_SPOOL="${LLMGE_LLM_SPOOL:-$(readlink -f ~/scratch)/multiaux/spool}"
        # Both tiers film every gene's best and worst seed, so their gene jobs do the same work.
        export LLMGE_GENE_CAPTURE=1
        if [ "$TIER" = vlmrepair ]; then
            export LLMGE_MUTATION_EVIDENCE=vlm
            # A parent is "failing" below 60% of the default configuration's score at this
            # budget (Walker2d-v5, 300k steps: 5,001 over 40 seeds, src/mutation_evidence.py).
            export LLMGE_EVIDENCE_BELOW=3000
        fi ;;
    repair)
        # The team's LLM server writes every gene, as in control. Only a mutation of a trained parent
        # scoring below 3,000 goes to an open-weight VLM, Llama 4 Maverick (Meta), hosted on OpenRouter
        # (one pinned provider), with the parent's score, learning-curve plot and frames (one grid per
        # filmed episode), the default configuration for comparison, and a request to diagnose and fix
        # (no random focus). The cheap check that chose this setup: docs/VLM_REPAIR_TIER.md.
        export LLMGE_REPAIR_API=openrouter LLMGE_REPAIR_MODEL="${LLMGE_REPAIR_MODEL:-meta-llama/llama-4-maverick}"
        export LLMGE_REPAIR_PROVIDER="${LLMGE_REPAIR_PROVIDER:-parasail}"
        export LLMGE_REPAIR_KEY_FILE="${LLMGE_REPAIR_KEY_FILE:-$HOME/.config/openrouter_key}"
        export LLMGE_REPAIR_TILE=1 LLMGE_REPAIR_MAX_SIDE=1344 LLMGE_REPAIR_FOCUS=0 LLMGE_REPAIR_SHOW_DEFAULT=1
        export LLMGE_EVIDENCE_PARTS=default,plot,frames
        export LLMGE_GENE_CAPTURE=1 LLMGE_MUTATION_EVIDENCE=vlm LLMGE_EVIDENCE_BELOW=3000
        [ -r "$LLMGE_REPAIR_KEY_FILE" ] || { echo "repair tier: no readable key file $LLMGE_REPAIR_KEY_FILE" >&2; [ "$DRY" = 1 ] || exit 1; } ;;
esac

# Repeat: own run name and training seeds (repeat 1: seeds 0-2, repeat 2: 1000-1002, ...).
RUN="cap_${TIER}_r${REPEAT}"                  # cost-cap: own run names and server port
export LLMGE_TRAIN_SEED=$(( (REPEAT - 1) * 1000 ))
export SEED="$LLMGE_TRAIN_SEED"                # the same seed for the sliding-boundaries driver
export LLMGE_EXCLUDE_NODES="$BAD_NODES"
# Same wall time for the sliding tier's gene jobs (its job script defaults to 1:30:00).
export GENE_SBATCH_FLAGS="-t $LLMGE_GENE_TIME --exclude=$BAD_NODES"
# Sliding tier (run_mesb.py): its gene timeout covers queue + training, so give it the same
# queue limit plus gene time as the other tiers, and keep a whole generation in flight.
export EXTRA_ARGS="--eval-timeout $(( LLMGE_EVAL_MAX_QUEUE_SECONDS + LLMGE_EVAL_NO_PROGRESS_TIMEOUT_SECONDS ))"
export GPU_JOBS="$LLMGE_POP_SIZE"
# Each run gets its own server port, so two servers on one node never clash.
export LLMGE_PORT=$(( 8100 + $(printf '%s' "$RUN" | cksum | cut -d' ' -f1) % 800 ))

if [ -n "${LLMGE_LLM_SPOOL:-}" ]; then
    SERVERS=0                                  # request spool: no LLM server at all
    unset LLMGE_HOSTNAME_FILE
elif [ -n "${LLMGE_HOSTNAME_FILE:-}" ]; then
    SERVERS=0                                  # shared server: start none, wait for it
    [ -r "$LLMGE_HOSTNAME_FILE" ] || echo "WARNING: $LLMGE_HOSTNAME_FILE not readable yet; controllers will wait for it" >&2
    # The server's port: LLMGE_SHARED_PORT, else the port file scripts/shared_server.sh writes next to
    # the hostname file. Without either the run would use its own port and never reach the server.
    PORT_FILE="$(dirname "$LLMGE_HOSTNAME_FILE")/port"
    if [ -n "${LLMGE_SHARED_PORT:-}" ]; then export LLMGE_PORT="$LLMGE_SHARED_PORT"
    elif [ -r "$PORT_FILE" ]; then export LLMGE_PORT="$(tr -dc 0-9 < "$PORT_FILE")"
    else echo "Shared server: no $PORT_FILE and no LLMGE_SHARED_PORT; ask the server host for the port" >&2; [ "$DRY" = 1 ] || exit 1
    fi
else
    SERVERS="${SERVER_JOBS:-21}"
    export LLMGE_HOSTNAME_FILE="$PWD/$RUN/hostname.log"  # this run's own server
fi
CONTROLLERS="${CONTROLLER_JOBS:-10}"
CTIME="${CONTROLLER_TIME:-18:00:00}"

if [ "$TIER" = vlm ] && [ -z "${LLMGE_VLM_HF_HOME:-}" ]; then
    echo "vlm tier: set LLMGE_VLM_HF_HOME to a Hugging Face cache with google/gemma-3-12b-it" >&2; exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "Uncommitted changes in the repo: every run must use a committed version. Commit or stash first." >&2
    git status --short --untracked-files=no >&2; [ "$DRY" = 1 ] || exit 1
fi
if [ -e "$RUN/chain_jobs.txt" ] && [ "$DRY" = 0 ] && [ "$RESUME" = 0 ]; then
    echo "$RUN already launched (see $RUN/chain_jobs.txt). To continue it after its jobs stopped: $0 $TIER $REPEAT --resume" >&2; exit 1
fi
# Settings that must match to resume (where the server is may change).
fixed_settings() { grep -E '^(LLMGE_|XQC_|MUJOCO_|USE_LLM_EMITTERS|GENE_SBATCH_FLAGS|SEED=|EXTRA_ARGS=|GPU_JOBS=)' | grep -vE '^(LLMGE_HOSTNAME_FILE|LLMGE_PORT)=' | sort; }
if [ "$RESUME" = 1 ]; then
    [ -r "$RUN/run_spec.txt" ] || { echo "$RUN has no run_spec.txt: nothing to resume" >&2; exit 1; }
    if ! diff <(fixed_settings < "$RUN/run_spec.txt" | sort -u) <(env | fixed_settings) >&2; then
        echo "$RUN was launched with other fixed settings (diff above: < launched, > now). Not resuming." >&2; exit 1
    fi
    if squeue -h -u "$USER" -n llm_opt -o '%i' | grep -qxFf <(grep -oE '[0-9]+' "$RUN/chain_jobs.txt" 2>/dev/null) 2>/dev/null; then
        echo "$RUN still has queued or running controller jobs (squeue -u $USER). Cancel them or let them finish first." >&2; exit 1
    fi
fi

SPEC=$(cat <<EOF
run=$RUN tier=$TIER repeat=$REPEAT commit=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD) user=$USER date=$(date -Is)
$(env | grep -E '^(LLMGE_|XQC_|MUJOCO_|USE_LLM_EMITTERS|GENE_SBATCH_FLAGS|SEED=|EXTRA_ARGS=|GPU_JOBS=)' | sort)
servers=$SERVERS controllers=$CONTROLLERS controller_time=$CTIME
EOF
)
echo "$SPEC"
if [ "$DRY" = 1 ]; then
    echo; echo "dry run: would run  scripts/llmge_chain.sh $RUN $SERVERS $CONTROLLERS $CTIME"; exit 0
fi
mkdir -p "$RUN"
if [ "$RESUME" = 1 ]; then { echo "# resumed $(date -Is)"; echo "$SPEC"; } >> "$RUN/run_spec.txt"
else echo "$SPEC" > "$RUN/run_spec.txt"; fi
scripts/llmge_chain.sh "$RUN" "$SERVERS" "$CONTROLLERS" "$CTIME"
echo
echo "Launched $RUN. Settings: $RUN/run_spec.txt. Per-generation stats will appear in"
echo "  $RUN/island_llama3_Mujoco-XQC/generation_stats.csv (sliding tier: mujoco_rl_output/$RUN/)"
