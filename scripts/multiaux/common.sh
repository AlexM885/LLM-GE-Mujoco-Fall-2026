# Shared settings and helpers for the multi-aux experiment scripts. Sourced by
# the launchers and job scripts in this directory, never run on its own.
#
#   MULTIAUX_ROOT   everything the experiment writes (default /storage/ice1/5/8/nsani3/multiaux)
#   MULTIAUX_REPO   the checkout the jobs run (default $MULTIAUX_ROOT/repo)
#   MULTIAUX_SBATCH_EXTRA   extra sbatch arguments for every training job, e.g.
#                   "--qos=coc-ice -C gpu-a100"; word-split on purpose. Jobs pass it
#                   on when they resubmit themselves.

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
MULTIAUX_LOGS="$MULTIAUX_ROOT/logs"
export MULTIAUX_ROOT MULTIAUX_REPO MULTIAUX_LOGS

ma_die() { echo "ERROR: $*" >&2; exit 1; }

ma_check_repo() {
    [ -f "$MULTIAUX_REPO/sota/XQC/train_xqc.py" ] && [ -d "$MULTIAUX_REPO/scripts/multiaux" ] \
        || ma_die "MULTIAUX_REPO=$MULTIAUX_REPO is not a checkout of the multi-aux branch"
}

# Run a command in the XQC venv without touching the caller's environment.
# env.sh sets JAX_PLATFORMS=cpu on GPU-less login nodes and activates the venv;
# neither may leak into jobs submitted later with sbatch --export=ALL (a leaked
# JAX_PLATFORMS=cpu would silently train every gene of a run on the CPU).
ma_in_xqc() {
    (
        export XQC_REPO="$MULTIAUX_REPO"
        set +u
        # shellcheck disable=SC1091
        source "$MULTIAUX_REPO/sota/XQC/pace/env.sh" || exit 1
        set -u
        "$@"
    )
}

# Jobs run the code in MULTIAUX_REPO; say so when a launcher runs from elsewhere.
ma_warn_other_checkout() {
    local mine
    mine=$(cd "$1/../.." && pwd -P)
    if [ "$mine" != "$(cd "$MULTIAUX_REPO" && pwd -P)" ]; then
        echo "WARNING: launching from $mine, but jobs run the checkout MULTIAUX_REPO=$MULTIAUX_REPO" >&2
    fi
}

ma_is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
ma_is_name() { [[ "$1" =~ ^[A-Za-z0-9._-]+$ ]]; }

# Float arithmetic without bc: ma_calc "<awk expression>"
ma_calc() { awk "BEGIN { printf \"%.10g\", $1 }"; }

ma_job_name() { echo "ma-$1-$2-s$3"; }          # stage arm outer_seed
ma_run_dir() { echo "$MULTIAUX_ROOT/$1/$2/seed$3"; }

# Ids of this user's queued or running jobs with exactly this name.
ma_active_jobs() { squeue -h -u "$USER" -n "$1" -o %i 2>/dev/null | tr '\n' ' ' | sed 's/ *$//'; }

ma_record_job() {  # stage_dir job_id what...
    local dir="$1" id="$2"; shift 2
    mkdir -p "$dir"
    echo "$(date '+%F %T') $id $*" >> "$dir/jobs.txt"
}

# Submit one training run (train_arm.sbatch) unless it is DONE or already queued.
#   ma_submit_arm STAGE ARM OUTER_SEED LIBRARY WEIGHTS
# LIBRARY and WEIGHTS empty = unshaped control. Reads NUM_SEEDS, MAX_STEPS,
# EVAL_INTERVAL, MODE, RESUBMITS_LEFT, DRY_RUN from the caller. Prints one line.
ma_submit_arm() {
    local stage="$1" arm="$2" outer="$3" library="$4" weights="$5"
    local name run_dir active id
    ma_is_name "$arm" || ma_die "bad arm name: $arm"
    name=$(ma_job_name "$stage" "$arm" "$outer")
    run_dir=$(ma_run_dir "$stage" "$arm" "$outer")
    if [ -f "$run_dir/DONE" ]; then
        printf '%-22s seed%-4s DONE, reusing %s\n' "$arm" "$outer" "$run_dir"
        return 0
    fi
    active=$(ma_active_jobs "$name")
    if [ -n "$active" ]; then
        printf '%-22s seed%-4s already queued/running as job %s, not resubmitting\n' "$arm" "$outer" "$active"
        return 0
    fi
    if [ -n "$library" ] && [ ! -f "$library" ]; then
        ma_die "$arm: library $library does not exist"
    fi
    # A started run keeps its settings (train_arm.sbatch enforces it at job start;
    # checking here fails before the job waits in the queue).
    if [ -f "$run_dir/run.env" ]; then
        local want_sha=""
        [ -n "$library" ] && want_sha=$(sha256sum "$library" | cut -d' ' -f1)
        grep -qxF "WEIGHTS=$(printf '%q' "$weights")" "$run_dir/run.env" \
            && grep -qxF "LIB_SHA=$(printf '%q' "$want_sha")" "$run_dir/run.env" \
            || ma_die "$run_dir was started with other weights or another library (see its run.env); use a new arm name or stage"
    fi
    if [ "${DRY_RUN:-0}" = 1 ]; then
        printf '%-22s seed%-4s DRY RUN: would submit %s LIBRARY=%s WEIGHTS=%s\n' \
            "$arm" "$outer" "$name" "${library:-<none>}" "${weights:-<none>}"
        return 0
    fi
    mkdir -p "$MULTIAUX_LOGS"
    # Values go through the environment, not --export=ALL,K=V: a JSON weight spec
    # contains commas, which --export would split.
    # shellcheck disable=SC2086
    id=$(ARM="$arm" STAGE="$stage" OUTER_SEED="$outer" LIBRARY="$library" WEIGHTS="$weights" \
         NUM_SEEDS="$NUM_SEEDS" MAX_STEPS="$MAX_STEPS" EVAL_INTERVAL="$EVAL_INTERVAL" \
         MODE="${MODE:-pbrs}" RESUBMITS_LEFT="${RESUBMITS_LEFT:-3}" \
         sbatch --parsable --job-name="$name" --output="$MULTIAUX_LOGS/%x-%j.out" \
             ${MULTIAUX_SBATCH_EXTRA:-} --export=ALL \
             "$MULTIAUX_REPO/scripts/multiaux/train_arm.sbatch") || ma_die "sbatch failed for $name"
    id="${id%%;*}"
    mkdir -p "$run_dir"
    echo "$id" >> "$run_dir/jobs.txt"
    ma_record_job "$MULTIAUX_ROOT/$stage" "$id" "$arm seed$outer library=${library:-none} weights=${weights:-none}"
    printf '%-22s seed%-4s submitted job %s\n' "$arm" "$outer" "$id"
}
