"""sbatch that waits out the per-user submit limit instead of losing the job.

PACE's coe-ice QOS allows at most 50 queued + running jobs per user. A
submission over that limit is rejected (QOSMaxSubmitJobPerUserLimit); that is
the scheduler's doing, not the gene's, so it must not drop or fail the gene.

* A rejection for the submit limit is retried every LLMGE_SUBMIT_RETRY_SECONDS
  (default 300) for up to LLMGE_SUBMIT_MAX_WAIT_SECONDS (default 24 h).
* LLMGE_MAX_USER_JOBS (default 0 = off) keeps headroom: before submitting,
  wait while the user already has at least that many jobs queued or running,
  so one run never takes the last slots another run needs.

Any other sbatch error is returned at once, as before.
"""

import getpass
import os
import subprocess
import time

QOS_LIMIT_MARKERS = ("QOSMaxSubmitJobPerUserLimit", "job submit limit")


def _env_int(name, default):
    try:
        return int(os.getenv(name, str(default)) or default)
    except ValueError:
        return default


def is_submit_limit_error(stderr):
    return any(marker in (stderr or "") for marker in QOS_LIMIT_MARKERS)


def user_job_count(run=subprocess.run):
    proc = run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i"], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    return len([line for line in proc.stdout.splitlines() if line.strip()])


def sbatch(argv, cwd=None, run=subprocess.run, sleep=time.sleep, clock=time.time, log=print):
    """Run ``argv`` (an sbatch command line) and return the CompletedProcess.

    Waits for headroom first, and retries submit-limit rejections; returns the
    last rejection if the limit does not clear within the maximum wait.
    """
    max_jobs = _env_int("LLMGE_MAX_USER_JOBS", 0)
    retry = max(1, _env_int("LLMGE_SUBMIT_RETRY_SECONDS", 300))
    deadline = clock() + _env_int("LLMGE_SUBMIT_MAX_WAIT_SECONDS", 24 * 3600)
    waited = False
    while True:
        if max_jobs:
            count = user_job_count(run)
            if count is not None and count >= max_jobs and clock() < deadline:
                if not waited:
                    log(f"\t‣ {count} jobs queued/running (headroom limit {max_jobs}); waiting to submit", flush=True)
                waited = True
                sleep(retry)
                continue
        proc = run(argv, cwd=cwd, capture_output=True, text=True)
        if proc.returncode == 0 or not is_submit_limit_error(proc.stderr) or clock() >= deadline:
            if waited and proc.returncode == 0:
                log("\t‣ Submitted after waiting for a free submit slot", flush=True)
            return proc
        log(f"\t‣ Submit limit reached ({proc.stderr.strip()[:120]}); retrying in {retry}s", flush=True)
        waited = True
        sleep(retry)
