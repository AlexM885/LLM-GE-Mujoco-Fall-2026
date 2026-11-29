"""Tests for src/eval_jobs.py (gene packing and queue-aware eval timeouts).

Standard library only:  python -m pytest --noconftest tests/test_eval_jobs.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval_jobs import (gene_output_path, job_ended, job_shared_with_running_gene,  # noqa: E402
                           packed_gene_state, packed_runline, pending_job_ids, update_eval_clock)


def check_contents(contents):
    """Same rules as run_improved.check_contents_for_error."""
    text = contents.lower()
    if "traceback" in text or "slurmstepd: error" in text:
        return False
    if "cancelled at" in text or "due to time limit" in text:
        return False
    if "job done" in text:
        return True
    if "begin slurm epilog" in text:
        return False
    return None


def test_packed_runline_runs_genes_in_parallel_with_separate_outputs(tmp_path):
    out_dir = str(tmp_path / "genes")
    script = packed_runline([("geneA", "sleep 1; echo A; echo Job Done"),
                             ("geneB", "sleep 1; echo B; echo Job Done")], out_dir)
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    a = Path(gene_output_path(out_dir, "geneA")).read_text()
    b = Path(gene_output_path(out_dir, "geneB")).read_text()
    assert "A" in a and "B" not in a
    assert "B" in b and "A" not in b
    assert "Packed genes finished" in result.stdout


def test_packed_runline_waits_for_slowest_gene(tmp_path):
    out_dir = str(tmp_path / "genes")
    script = packed_runline([("fast", "echo Job Done"), ("slow", "sleep 2; echo Job Done")], out_dir)
    subprocess.run(["bash", "-c", script], check=True, timeout=30)
    assert "Job Done" in Path(gene_output_path(out_dir, "slow")).read_text()


def test_packed_runline_keeps_shell_operators_inside_each_gene(tmp_path):
    # Real runlines chain commands with && (aux reward prefix, XQC env.sh).
    out_dir = str(tmp_path / "genes")
    script = packed_runline([("g", "export X=1 && echo value=$X && echo Job Done")], out_dir)
    subprocess.run(["bash", "-c", script], check=True, timeout=30)
    assert "value=1" in Path(gene_output_path(out_dir, "g")).read_text()


def test_packed_gene_state():
    assert packed_gene_state("training...\nJob Done\n", None, check_contents) is True
    assert packed_gene_state("Traceback (most recent call last)", None, check_contents) is False
    # Gene still running, job still running.
    assert packed_gene_state("training...", "Launching Python Evaluation", check_contents) is None
    # No gene file yet, job still running.
    assert packed_gene_state(None, "Launching Python Evaluation", check_contents) is None
    # Job hit its time limit before the gene finished.
    assert packed_gene_state("training...", "slurmstepd: error: *** JOB 1 CANCELLED AT ... DUE TO TIME LIMIT",
                             check_contents) is False
    # Job is over (epilog) but this gene never wrote a verdict.
    assert packed_gene_state(None, "Begin Slurm Epilog: Nov-08-2026", check_contents) is False
    # The gene's own verdict wins over the job's end markers.
    assert packed_gene_state("Job Done", "Begin Slurm Epilog", check_contents) is True


def test_job_ended():
    assert job_ended("Begin Slurm Epilog") and job_ended("CANCELLED AT 2026") and not job_ended("") \
        and not job_ended(None) and not job_ended("Launching Python Evaluation")


def test_update_eval_clock_holds_clock_while_pending():
    entry = {"results_job": "123", "eval_start_time": 0.0, "submit_time": 0.0}
    assert update_eval_clock(entry, {"123"}, now=500.0) is False
    assert entry["eval_start_time"] == 500.0          # clock pushed to now while queued
    assert update_eval_clock(entry, {"999"}, now=900.0) is False
    assert entry["eval_start_time"] == 500.0          # running: clock left alone from here on


def test_update_eval_clock_holds_duplicates_waiting_on_their_original():
    # control_r98 gen 0: copies of a gene that queued ~2 h timed out with -inf while the original
    # trained fine, because "duplicate of X" is never a pending job id.
    entry = {"results_job": "duplicate of A", "duplicate_of": "A", "eval_start_time": 0.0}
    for now in (3600.0, 9000.0, 20_000.0):
        assert update_eval_clock(entry, {"123"}, now=now, max_queue_seconds=60) is False
        assert entry["eval_start_time"] == now     # never counts toward the no-progress timeout
    assert update_eval_clock(entry, None, now=30_000.0) is False
    assert entry["eval_start_time"] == 30_000.0


def test_update_eval_clock_unknown_queue_leaves_clock_alone():
    entry = {"results_job": "123", "eval_start_time": 10.0, "submit_time": 10.0}
    assert update_eval_clock(entry, None, now=500.0) is False
    assert entry["eval_start_time"] == 10.0


def test_update_eval_clock_queue_limit():
    entry = {"results_job": 7, "eval_start_time": 0.0, "submit_time": 0.0}
    assert update_eval_clock(entry, {"7"}, now=100.0, max_queue_seconds=200) is False
    assert update_eval_clock(entry, {"7"}, now=300.0, max_queue_seconds=200) is True
    assert update_eval_clock(entry, {"7"}, now=10_000.0, max_queue_seconds=0) is False  # 0 = no limit


def test_pending_job_ids_parses_squeue():
    fake = lambda *a, **k: SimpleNamespace(returncode=0, stdout="101\n 102 \n\n")
    assert pending_job_ids(run=fake) == {"101", "102"}


def test_pending_job_ids_returns_none_on_failure():
    assert pending_job_ids(run=lambda *a, **k: SimpleNamespace(returncode=1, stdout="")) is None

    def boom(*a, **k):
        raise FileNotFoundError("squeue")
    assert pending_job_ids(run=boom) is None


def test_job_shared_with_running_gene():
    data = {"a": {"results_job": "5", "status": "running eval"},
            "b": {"results_job": "5", "status": "running eval"},
            "c": {"results_job": "6", "status": "running eval"}}
    assert job_shared_with_running_gene(data, "5", "a")      # b still needs job 5
    data["b"]["status"] = "FAILED: TIMEOUT"
    assert not job_shared_with_running_gene(data, "5", "a")  # nobody else: safe to cancel
    assert not job_shared_with_running_gene(data, "6", "c")


# --- src/generation_stats.py ---

from src.generation_stats import (COLUMNS, TIMING_COLUMNS, append_row, classify, generation_row,  # noqa: E402
                                  timing_columns)

INVALID = (float("-inf"), float("inf"))


def test_classify_gene_outcomes():
    ok = {"status": "completed", "metrics": {"mean_reward": 3000.0}}
    assert classify(ok, INVALID, "mean_reward", -999999.0) == "trained_ok"
    assert classify({**ok, "duplicate_of": "x"}, INVALID, "mean_reward", -999999.0) == "duplicate"
    assert classify({"status": "FAILED: TIMEOUT"}, INVALID, "mean_reward", -999999.0) == "timeout"
    assert classify({"status": "FAILED: TIMEOUT", "duplicate_of": "x"}, INVALID, "mean_reward",
                    -999999.0) == "timeout"
    assert classify({"status": "FAILED: QUEUE TIMEOUT"}, INVALID, "mean_reward", -999999.0) == "timeout"
    assert classify({"status": "completed", "fitness": INVALID}, INVALID, "mean_reward", -999999.0) == "failed"
    sentinel = {"status": "completed", "metrics": {"mean_reward": -999999.0}}
    assert classify(sentinel, INVALID, "mean_reward", -999999.0) == "failed"
    # a parent copy left by a failed crossover / mutation: its record is older than the generation
    parent = {**ok, "start_time": 100.0}
    assert classify(parent, INVALID, "mean_reward", -999999.0, since=500.0) == "unchanged"
    assert classify({**ok, "start_time": 600.0}, INVALID, "mean_reward", -999999.0, since=500.0) == "trained_ok"
    assert classify(parent, INVALID, "mean_reward", -999999.0) == "trained_ok"   # generation 0: no `since`


def test_generation_row_and_csv(tmp_path):
    entries = [{"status": "completed", "metrics": {"mean_reward": 100.0}},
               {"status": "completed", "metrics": {"mean_reward": 300.0}, "duplicate_of": "a"},
               {"status": "FAILED: TIMEOUT"},
               {"status": "completed", "fitness": INVALID}]
    row = generation_row(3, entries, [100.0, 500.0, 300.0], 3, 2, 40, INVALID, "mean_reward", -999999.0, now=0)
    assert (row["offspring"], row["trained_ok"], row["duplicates"], row["timeouts"], row["failed"]) == (4, 1, 1, 1, 1)
    assert row["unchanged"] == 0
    assert (row["archive_updates"], row["archive_cells"], row["best"], row["median_archive"], row["qd_score"]) \
        == (2, 3, 500.0, 300.0, 900.0)
    path = append_row(str(tmp_path), row)
    append_row(str(tmp_path), {**row, "generation": 4})
    lines = open(path).read().splitlines()
    assert lines[0].split(",") == COLUMNS and len(lines) == 3


def test_timing_columns():
    phases = {"start": 0, "crossover_done": 120, "mutation_done": 300, "genes_done": 3900,
              "vlm_start": 3900, "vlm_done": 4500, "end": 4560}
    genes = [
        {"submit_time": 300, "eval_start_time": 900, "finish_time": 2700},    # 10 min queue, 30 train
        {"submit_time": 300, "eval_start_time": 2100, "finish_time": 3900},   # 30 min queue, 30 train
        {"submit_time": 300, "eval_start_time": 300, "finish_time": 600},     # 0 queue, 5 train
        {"submit_time": 300, "eval_start_time": 1500},                        # timed out: queue only
        {"submit_time": 310, "eval_start_time": 310, "finish_time": 310, "duplicate_of": "x"},
        {"submit_time": -500, "eval_start_time": -400, "finish_time": -100},  # parent from an older gen
        {},                                                                   # never submitted
    ]
    t = timing_columns(phases, genes, since=0)
    assert set(t) == set(TIMING_COLUMNS)
    assert (t["llm_min"], t["crossover_min"], t["mutation_min"]) == (5.0, 2.0, 3.0)
    assert t["genes_min"] == 60.0 and t["vlm_min"] == 10.0 and t["generation_min"] == 76.0
    assert (t["gene_queue_median_min"], t["gene_queue_max_min"]) == (15.0, 30.0)
    assert (t["gene_train_median_min"], t["gene_train_max_min"]) == (30.0, 30.0)


def test_timing_columns_generation0_and_missing_marks():
    t = timing_columns({"start": 0, "llm_done": 600, "end": 1200}, [], since=0)
    assert t["llm_min"] == 10.0 and t["crossover_min"] == "" and t["mutation_min"] == ""
    assert t["genes_min"] == "" and t["gene_train_median_min"] == "" and t["vlm_min"] == ""
    assert t["generation_min"] == 20.0
    assert all(v == "" for v in timing_columns({}, [], since=0).values())


def test_generation_csv_has_timing_columns(tmp_path):
    row = generation_row(0, [], [], 0, 0, 0, INVALID, "mean_reward", -999999.0, now=0)
    path = append_row(str(tmp_path), row)   # no timing marks: columns present but blank
    header, line = open(path).read().splitlines()
    assert header.split(",") == COLUMNS and header.endswith("generation_min")
    assert line.count(",") == len(COLUMNS) - 1


def _dry_run(tier, repeat="1"):
    repo = Path(__file__).resolve().parents[1]
    out = subprocess.run(["bash", str(repo / "scripts" / "tiered_run.sh"), tier, repeat, "--dry-run"],
                         capture_output=True, text=True, cwd=repo,
                         env={k: v for k, v in os.environ.items()
                              if not k.startswith(("LLMGE_", "XQC_", "MUJOCO_"))})
    assert out.returncode == 0, out.stderr
    return dict(line.split("=", 1) for line in out.stdout.splitlines()
                if "=" in line and " " not in line.split("=", 1)[0])


def test_tiered_run_fixed_settings_same_for_every_tier():
    settings = {tier: _dry_run(tier) for tier in ("control", "emitters", "sliding")}
    fixed = ["XQC_EVAL_TIMESTEPS", "XQC_EVAL_SEEDS", "LLMGE_POP_SIZE", "MUJOCO_TOTAL_TIMESTEPS",
             "LLMGE_XQC_EVAL_INTERVAL", "LLMGE_GENES_PER_JOB", "LLMGE_GENE_TIME", "GENE_SBATCH_FLAGS",
             "LLMGE_EVAL_NO_PROGRESS_TIMEOUT_SECONDS", "EXTRA_ARGS", "LLMGE_TRAIN_SEED"]
    for key in fixed:
        assert len({s[key] for s in settings.values()}) == 1, key
    s = settings["control"]
    assert s["XQC_EVAL_TIMESTEPS"] == "300000" and s["XQC_EVAL_SEEDS"] == "3"
    assert s["LLMGE_XQC_EVAL_INTERVAL"] == "25000" and s["LLMGE_GENES_PER_JOB"] == "2"
    # the sliding tier's gene jobs get the same wall time and bad-node list as the others
    # gene jobs take any GPU: no -C override of the job scripts' nvidia-gpu constraint
    assert s["GENE_SBATCH_FLAGS"].startswith(f"-t {s['LLMGE_GENE_TIME']} --exclude=")
    assert "atl1-1-03-010-25-0" in s["GENE_SBATCH_FLAGS"]
    assert (settings["control"]["USE_LLM_EMITTERS"], settings["emitters"]["USE_LLM_EMITTERS"]) == ("0", "1")
    assert settings["sliding"]["LLMGE_SLIDING_BOUNDARIES"] == "1"


def test_tiered_run_repeats_differ_only_in_seed_and_name():
    r1, r2 = _dry_run("control", "1"), _dry_run("control", "2")
    assert (r1["LLMGE_TRAIN_SEED"], r2["LLMGE_TRAIN_SEED"]) == ("0", "1000")
    assert r1["SEED"] == r1["LLMGE_TRAIN_SEED"]
    differ = {k for k in r1 if r1.get(k) != r2.get(k)} - {"date", "LLMGE_PORT", "LLMGE_HOSTNAME_FILE"}
    assert differ <= {"LLMGE_TRAIN_SEED", "SEED", "run", "repeat"}, differ


def _tiered(args, tmp_path, **env_extra):
    """Run tiered_run.sh with fake sbatch/squeue on PATH (records submissions, never queues real jobs)."""
    repo = Path(__file__).resolve().parents[1]
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "sbatch").write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/sbatch.log\necho $((RANDOM + 100000))\n')
    (fake / "squeue").write_text("#!/bin/bash\nexit 0\n")
    for f in ("sbatch", "squeue"):
        (fake / f).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMGE_", "XQC_", "MUJOCO_"))}
    env["PATH"] = f"{fake}:{env['PATH']}"
    env.update(env_extra)
    return subprocess.run(["bash", str(repo / "scripts" / "tiered_run.sh"), *args],
                          capture_output=True, text=True, cwd=repo, env=env)


def test_tiered_run_shared_server_port_comes_from_port_file(tmp_path):
    (tmp_path / "port").write_text("8742\n")
    out = _tiered(["control", "1", "--dry-run"], tmp_path, LLMGE_HOSTNAME_FILE=str(tmp_path / "hostname.log"))
    assert out.returncode == 0, out.stderr
    assert "\nLLMGE_PORT=8742\n" in out.stdout and "servers=0" in out.stdout
    # no port file and no LLMGE_SHARED_PORT: the run would never reach the server, so say so
    (tmp_path / "port").unlink()
    out = _tiered(["control", "1", "--dry-run"], tmp_path, LLMGE_HOSTNAME_FILE=str(tmp_path / "hostname.log"))
    assert "no " in out.stderr and "port" in out.stderr


def test_tiered_run_resume(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    run = repo / "cap_control_r97"
    (tmp_path / "port").write_text("8742\n")
    shared = {"LLMGE_HOSTNAME_FILE": str(tmp_path / "hostname.log")}
    spec = _tiered(["control", "97", "--dry-run"], tmp_path, **shared).stdout
    try:
        run.mkdir()
        (run / "chain_jobs.txt").write_text("controllers: 1 2\n")
        # relaunching without --resume is refused, and says how to resume
        out = _tiered(["control", "97"], tmp_path, **shared)
        assert out.returncode == 1 and "--resume" in out.stderr
        # other fixed settings than at launch: refused, nothing submitted
        (run / "run_spec.txt").write_text(spec.replace("XQC_EVAL_TIMESTEPS=300000", "XQC_EVAL_TIMESTEPS=500000"))
        out = _tiered(["control", "97", "--resume"], tmp_path, **shared)
        assert out.returncode == 1 and "Not resuming" in out.stderr
        assert not (tmp_path / "sbatch.log").exists()
        # same settings (the server may have moved): only a controller chain is queued
        (run / "run_spec.txt").write_text(spec.replace(str(tmp_path), "/old/shared/dir"))
        out = _tiered(["control", "97", "--resume"], tmp_path, **shared)
        assert out.returncode == 0, out.stderr
        calls = (tmp_path / "sbatch.log").read_text().splitlines()
        assert calls and all("run.sh" in c for c in calls), calls      # no server jobs
        assert "# resumed" in (run / "run_spec.txt").read_text()
    finally:
        shutil.rmtree(run, ignore_errors=True)
