# Shared settings and helpers for the multi-aux experiment scripts. Sourced by
# the launchers and job scripts in this directory, never run on its own.
#
#   MULTIAUX_ROOT   everything the experiment writes (default /storage/ice1/5/8/nsani3/multiaux)
#   MULTIAUX_REPO   the checkout the jobs run (default $MULTIAUX_ROOT/repo)
#   MULTIAUX_SBATCH_EXTRA   extra sbatch arguments for every training job, e.g.
#                   "--qos=coc-ice -C gpu-a100"; word-split on purpose. Jobs pass it
#                   on when they resubmit themselves. A -C here replaces
#                   train_arm.sbatch's -C nvidia-gpu: name NVIDIA features only.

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

# The ids among "$@" that are still queued or running for this user (one line,
# possibly empty). Finished ids are simply absent from squeue, never an error;
# fails (status 1) only when squeue itself fails, so a caller never mistakes
# "cannot tell" for "nothing running".
ma_still_active() {
    local all id hits=()
    all=$(squeue -h -u "$USER" -o %i 2>/dev/null) || return 1
    all=" $(echo $all) "
    for id in "$@"; do
        [[ "$all" == *" $id "* ]] && hits+=("$id")
    done
    echo "${hits[*]}"
}

# True when the Slurm allocation of this job includes a GPU (whatever
# nvidia-smi says): Slurm sets SLURM_JOB_GPUS / SLURM_GPUS_ON_NODE and
# CUDA_VISIBLE_DEVICES for --gres=gpu jobs.
ma_gpu_allocated() {
    # SLURM_JOB_GPUS and CUDA_VISIBLE_DEVICES list device indices ("0" = GPU 0);
    # SLURM_GPUS_ON_NODE is a count.
    [ -n "${SLURM_JOB_GPUS:-}" ] && return 0
    [[ "${SLURM_GPUS_ON_NODE:-0}" =~ ^[0-9]+$ ]] && [ "${SLURM_GPUS_ON_NODE:-0}" -gt 0 ] && return 0
    case "${CUDA_VISIBLE_DEVICES:-}" in ""|-1|NoDevFiles) return 1 ;; *) return 0 ;; esac
}

# Fail unless MODEL_ID can be loaded offline from HF_HOME: with
# HF_HUB_OFFLINE=1, transformers only finds a model that has a snapshot
# (config.json) under $HF_HOME/hub. A local directory MODEL_ID needs its own
# config.json.  ma_check_hf_model HF_HOME MODEL_ID HF_HUB_OFFLINE
ma_check_hf_model() {
    local home="$1" model="$2" offline="$3"
    if [ -d "$model" ]; then
        [ -f "$model/config.json" ] || ma_die "MODEL_ID=$model is a directory without config.json"
        return 0
    fi
    [ "$offline" = 1 ] || return 0
    compgen -G "$home/hub/models--${model//\//--}/snapshots/*/config.json" >/dev/null \
        || ma_die "HF_HUB_OFFLINE=1 but $home/hub has no snapshot of $model (no models--${model//\//--}/snapshots/*/config.json); set MULTIAUX_HF_HOME to the cache that has it"
}

# The identity keys a launcher knows, as train_arm.sbatch writes them to
# run.env (printf %q). A started run must keep them, DONE or not.
#   ma_check_run_env RUN_DIR LIBRARY WEIGHTS   (reads NUM_SEEDS MAX_STEPS EVAL_INTERVAL MODE)
ma_check_run_env() {
    local run_dir="$1" library="$2" weights="$3" sha="" k want got diffs=()
    [ -f "$run_dir/run.env" ] || return 0
    if [ -n "$library" ]; then
        if [ -f "$library" ]; then
            sha=$(sha256sum "$library" | cut -d' ' -f1)
        else
            # The job trains from its frozen copy; a moved source is not a new library.
            sha=$(sha256sum "$run_dir/library.json" | cut -d' ' -f1)
            echo "WARNING: $library is gone; checking $run_dir against its frozen library.json" >&2
        fi
    fi
    local -A expect=([WEIGHTS]="$weights" [LIB_SHA]="$sha" [AUX_MODE]="${library:+${MODE:-pbrs}}"
                     [NUM_SEEDS]="$NUM_SEEDS" [MAX_STEPS]="$MAX_STEPS" [EVAL_INTERVAL]="$EVAL_INTERVAL")
    for k in WEIGHTS LIB_SHA AUX_MODE NUM_SEEDS MAX_STEPS EVAL_INTERVAL; do
        want=$(printf '%q' "${expect[$k]}")
        got=$(sed -n "s/^$k=//p" "$run_dir/run.env" | head -1)
        [ "$got" = "$want" ] || diffs+=("$k: run.env ${got:-<missing>}, now $want")
    done
    [ "${#diffs[@]}" -eq 0 ] || ma_die "$run_dir was started with other weights, library or settings ($(IFS=';'; echo "${diffs[*]}")); use a new arm name or stage"
}

ma_record_job() {  # stage_dir job_id what...
    local dir="$1" id="$2"; shift 2
    mkdir -p "$dir"
    echo "$(date '+%F %T') $id $*" >> "$dir/jobs.txt"
}

# Submit one training run (train_arm.sbatch) unless it is DONE or already queued.
# A run dir with a run.env must match this call's settings first (else: die).
#   ma_submit_arm STAGE ARM OUTER_SEED LIBRARY WEIGHTS
# LIBRARY and WEIGHTS empty = unshaped control. Reads NUM_SEEDS, MAX_STEPS,
# EVAL_INTERVAL, MODE, RESUBMITS_LEFT, DRY_RUN from the caller. Prints one line.
ma_submit_arm() {
    local stage="$1" arm="$2" outer="$3" library="$4" weights="$5"
    local name run_dir active id
    ma_is_name "$arm" || ma_die "bad arm name: $arm"
    name=$(ma_job_name "$stage" "$arm" "$outer")
    run_dir=$(ma_run_dir "$stage" "$arm" "$outer")
    # A started run (run.env) trains from its frozen library.json; only a new
    # run needs the source file.
    if [ -n "$library" ] && [ ! -f "$library" ] \
            && ! { [ -f "$run_dir/library.json" ] && [ -f "$run_dir/run.env" ]; }; then
        ma_die "$arm: library $library does not exist"
    fi
    # A started run keeps its settings, DONE or not: a DONE run trained with
    # other weights or another library is never reused under this arm's name.
    # (train_arm.sbatch enforces it again at job start; checking here fails
    # before the job waits in the queue.)
    ma_check_run_env "$run_dir" "$library" "$weights"
    if [ -f "$run_dir/DONE" ]; then
        printf '%-22s seed%-4s DONE, reusing %s\n' "$arm" "$outer" "$run_dir"
        return 0
    fi
    active=$(ma_active_jobs "$name")
    if [ -n "$active" ]; then
        printf '%-22s seed%-4s already queued/running as job %s, not resubmitting\n' "$arm" "$outer" "$active"
        return 0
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
