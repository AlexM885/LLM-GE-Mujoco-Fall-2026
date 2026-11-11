#!/bin/bash
# Progress of the archive-axes evolution runs (launch_axes_run.sh).
#
#   scripts/multiaux/axes_status.sh [RUN_NAME...]
#
# Without arguments: every run of the checkout ($MULTIAUX_REPO/*/axes_run.env).
# Per run: its arm and settings (axes_run.env), then one line per finished
# generation: genes evaluated (new gene ids of that generation; an offspring
# that came through variation unchanged is its parent, not a new gene), how
# many of them trained (valid), archive cells filled on the run's own axes, QD
# score (sum of the cells' best return, as the controller prints it) and best
# return, plus running totals. Then the run's Slurm jobs still queued or
# running: its server / controller chain (RUN/chain_jobs.txt) and the LLM and
# gene jobs its controllers submitted (job ids from the controllers' logs).
#
# Reads only what the controller writes as text after each generation's
# checkpoint, RUN/island_*/archive_log.csv and gene_log.csv (run_improved.py
# write_archive_log): a generation appears once it is complete. Gene results
# are sota/XQC/llmge/results/<gene_id>_results.csv, checkpoints
# RUN/island_*/checkpoint_gen_<g>.pkl and RUN/global_data/. Standard tools and
# python3 (standard library) only: runs on the login node.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT
if command -v squeue >/dev/null 2>&1 && squeue -h -u "$USER" -o "%i|%j|%T|%M|%l" > "$QUEUE" 2>/dev/null; then
    QUEUE_OK=1
else
    QUEUE_OK=0
fi

python3 - "$MULTIAUX_REPO" "$QUEUE" "$QUEUE_OK" "$@" <<'PY'
import collections, csv, glob, os, re, sys

repo, queue_file, queue_ok, names = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4:]
if not names:
    names = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(repo, "*", "axes_run.env")))
    if not names:
        print(f"no axes runs in {repo} (no */axes_run.env)")
queue = {}
if queue_ok:
    for line in open(queue_file):
        parts = line.rstrip("\n").split("|")
        if len(parts) == 5:
            queue[parts[0].split("_")[0]] = parts[1:]


def rows(path):
    try:
        with open(path, newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def fmt(value, digits=0):
    return f"{value:.{digits}f}" if value == value else "-"


for name in names:
    run = os.path.join(repo, name)
    print(f"== {name} ==")
    if not os.path.isdir(run):
        print(f"  no such run directory: {run}\n")
        continue
    settings = {}
    try:
        for line in open(os.path.join(run, "axes_run.env")):
            if not line.startswith("#") and "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                settings[key] = value.replace("\\", "")
    except OSError:
        print("  no axes_run.env (not started by launch_axes_run.sh)")
    if settings:
        print(f"  arm {settings.get('ARM', '?')}: {settings.get('LLMGE_MAP_DESCRIPTORS', '?')}, "
              f"{settings.get('LLMGE_MAP_BINS', '?')} bins per axis")
        gens = settings.get("LLMGE_NUM_GENERATIONS", "")
        print(f"  pop {settings.get('LLMGE_POP_SIZE', '?')}, generations 0..{int(gens) - 1 if gens.isdigit() else '?'}, "
              f"{settings.get('XQC_EVAL_TIMESTEPS', '?')} steps x {settings.get('XQC_EVAL_SEEDS', '?')} seeds per gene")

    islands = sorted(glob.glob(os.path.join(run, "island_*")))
    archive = [r for d in islands for r in rows(os.path.join(d, "archive_log.csv"))]
    genes = [r for d in islands for r in rows(os.path.join(d, "gene_log.csv"))]
    if not archive:
        print("  no finished generation yet (no island_*/archive_log.csv)")
    else:
        seen, new, valid = set(), collections.Counter(), collections.Counter()
        for r in genes:
            gene, gen = r.get("gene_id"), r.get("generation")
            if not gene or gene in seen:
                continue
            seen.add(gene)
            new[gen] += 1
            valid[gen] += r.get("valid") == "1"
        last = {r["generation"]: r for r in archive}      # a repeated generation: its last row
        print(f"  {'gen':>4} {'genes':>6} {'valid':>6} {'cells':>10} {'QD score':>11} {'best':>9}"
              f" {'genes(sum)':>11} {'valid(sum)':>11}")
        total = total_valid = 0
        for gen in sorted(last, key=lambda g: int(g) if g.isdigit() else -1):
            r = last[gen]
            total += new[gen]
            total_valid += valid[gen]
            cells = f"{r.get('cells', '?')}/{r.get('total_cells', '?')}"
            print(f"  {gen:>4} {new[gen]:>6} {valid[gen]:>6} {cells:>10} {fmt(number(r.get('qd_score')), 1):>11}"
                  f" {fmt(number(r.get('best')), 1):>9} {total:>11} {total_valid:>11}")
        checkpoints = glob.glob(os.path.join(run, "island_*", "checkpoint_gen_*.pkl"))
        newest = max((int(re.search(r"_(\d+)\.pkl$", p).group(1)) for p in checkpoints), default=None)
        print(f"  newest checkpoint: generation {newest if newest is not None else '-'}")

    # Slurm jobs of this run.
    chain = {"servers": [], "controllers": []}
    try:
        for line in open(os.path.join(run, "chain_jobs.txt")):
            kind, _, ids = line.partition(":")
            if kind in chain:
                chain[kind] += ids.split()
    except OSError:
        pass
    if not queue_ok:
        print("  jobs: squeue not available here\n")
        continue
    for kind in ("servers", "controllers"):
        live = [f"{j} {queue[j][1]} {queue[j][2]}" for j in chain[kind] if j in queue]
        waiting = sum(1 for j in chain[kind] if j in queue and queue[j][1] == "PENDING")
        print(f"  {kind}: {len(chain[kind])} submitted, {len(live)} in the queue ({waiting} pending)"
              + (": " + "; ".join(l for l in live if "PENDING" not in l) if len(live) > waiting else ""))
    # LLM and gene jobs: ids the run's controllers reported ("Submitted batch job N").
    submitted = set()
    for job in chain["controllers"]:
        log = os.path.join(repo, "run_job_outputs", "islands", f"slurm-{job}.out")
        if job in queue and queue[job][1] != "RUNNING":
            continue
        try:
            with open(log, errors="replace") as fh:
                for line in fh:
                    if "Submitted batch job" in line:
                        submitted.update(re.findall(r"Submitted batch job (\d+)", line))
        except OSError:
            continue
    counts = collections.Counter((queue[j][0], queue[j][1]) for j in submitted if j in queue)
    if counts:
        print("  submitted by its controllers, still in the queue: "
              + ", ".join(f"{n} {job} {state}" for (job, state), n in sorted(counts.items())))
    else:
        print("  submitted by its controllers, still in the queue: none")
    print()
PY
