#!/bin/bash
# One-screen status of the multi-aux experiment.
#
#   scripts/multiaux/status.sh [HOURS]
#
# Queue, Stage 1 progress, every Stage 2 run (last eval step and mean return
# from summary.json, DONE, jobs used, last history line), Stage 3 job ids, and
# the Traceback / ERROR lines of slurm logs modified in the last HOURS (24).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
HOURS="${1:-24}"
ma_is_uint "$HOURS" || ma_die "usage: status.sh [HOURS]"

echo "== queue ($USER) =="
if command -v squeue >/dev/null 2>&1; then
    squeue -u "$USER" -o "%.10i %.9P %.34j %.8T %.10M %.10L %R" 2>/dev/null || echo "(squeue failed)"
else
    echo "(no squeue on this host)"
fi

python3 - "$MULTIAUX_ROOT" <<'PY'
import glob, json, os, sys
root = sys.argv[1]

def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None

def tail(path):
    try:
        with open(path) as fh:
            lines = [l.rstrip() for l in fh if l.strip()]
        return lines[-1] if lines else ""
    except OSError:
        return ""

s1 = os.path.join(root, "stage1")
print("\n== stage1 ==")
if not os.path.isdir(s1):
    print("not started")
else:
    parents = []
    if os.path.isfile(os.path.join(s1, "parents.txt")):
        parents = [l.split() for l in open(os.path.join(s1, "parents.txt")) if l.strip()]
    done = [p for p in parents if os.path.isfile(os.path.join(s1, "captures", p[0], "manifest.json"))
            and os.path.isfile(os.path.join(s1, "captures", p[0], "states.npz"))]
    print(f"parents {len(parents)} ({', '.join(p[1] + ':' + p[0] for p in parents) or '-'}); captured {len(done)}")
    libs = glob.glob(os.path.join(s1, "libraries", "library_*.json"))
    rep = load(os.path.join(s1, "libraries", "report.json"))
    print(f"libraries {len(libs)}; report {'yes' if rep else 'no'}")
    if rep:
        for mode, pick in (rep.get("picks") or {}).items():
            print(f"  pick {mode:<9} " + (f"sample {pick['sample']} {pick['file']}" if pick else "NONE"))

for stage in ("stage2a", "stage2b"):
    sroot = os.path.join(root, stage)
    print(f"\n== {stage} ==")
    runs = sorted(glob.glob(os.path.join(sroot, "*", "seed*")))
    if not runs:
        print("not started")
        continue
    print(f"{'arm':<14} {'seed':<7} {'step':>8} {'mean ret':>9} {'done':<5} {'jobs':>4}  last event")
    for run in runs:
        arm, seed = run.split(os.sep)[-2:]
        summ = load(os.path.join(run, "summary.json")) or {}
        jobs = len([l for l in open(os.path.join(run, "jobs.txt"))]) if os.path.isfile(os.path.join(run, "jobs.txt")) else 0
        step = summ.get("last_env_step", "-")
        ret = summ.get("last_mean_return")
        ret = f"{ret:9.1f}" if isinstance(ret, (int, float)) else f"{'-':>9}"
        last = tail(os.path.join(run, "history.log"))
        print(f"{arm:<14} {seed:<7} {step:>8} {ret} {'DONE' if os.path.isfile(os.path.join(run, 'DONE')) else '':<5} "
              f"{jobs:>4}  {last[:110]}")
    rep = load(os.path.join(sroot, "report.json"))
    if rep and (rep.get("decisions") or {}).get("stage3_gate"):
        print(f"stage 3 gate: {rep['decisions']['stage3_gate']['passed']} (report {rep.get('generated')})")
    if rep and rep.get("sweep"):
        print(f"sweep choice: TOTAL={rep['sweep']['chosen_total']} final={rep['sweep']['final']}")

print("\n== stage3 ==")
p = os.path.join(root, "stage3", "jobs.txt")
print("\n".join(l.rstrip() for l in open(p).readlines()[-4:]) if os.path.isfile(p) else "not started")
PY

echo
echo "== errors in $MULTIAUX_LOGS (modified in the last ${HOURS} h) =="
if [ -d "$MULTIAUX_LOGS" ]; then
    FOUND=0
    while IFS= read -r f; do
        if grep -qE 'Traceback|ERROR|Error:|CANCELLED|DUE TO TIME LIMIT|oom-kill|Out Of Memory' "$f"; then
            FOUND=1
            echo "-- $(basename "$f")"
            grep -nE 'Traceback|ERROR|Error:|CANCELLED|DUE TO TIME LIMIT|oom-kill|Out Of Memory' "$f" | head -5 | cut -c1-200
        fi
    done < <(find "$MULTIAUX_LOGS" -maxdepth 1 -name '*.out' -mmin "-$(( HOURS * 60 ))" 2>/dev/null | sort)
    [ "$FOUND" = 0 ] && echo "none"
else
    echo "(no logs yet)"
fi
