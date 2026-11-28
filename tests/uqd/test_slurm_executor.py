"""SlurmExecutor timeouts and submission flags, against a fake sbatch/squeue/sacct."""

import os
import types

import pytest

from src.uqd import executors
from src.uqd.executors import SlurmExecutor


class FakeSlurm:
    """Scripted scheduler: each job follows a timeline of (time, event) steps.

    Events: "start" (Slurm creates the job's log), "done" (the job writes its
    result file), "end" (the job leaves the queue). ``final_state`` is what
    sacct reports once it has left.
    """

    def __init__(self, monkeypatch, timelines, final_state="COMPLETED", done_path=None):
        self.done_path = done_path
        self.clock = 0.0
        self.timelines = timelines
        self.final_state = final_state
        self.calls = []
        self.jobs = {}          # job id -> {"log", "done", "left", "steps"}
        self.cancelled = []
        monkeypatch.setattr(executors.time, "time", lambda: self.clock)
        monkeypatch.setattr(executors.time, "sleep", self.sleep)
        monkeypatch.setattr(executors.subprocess, "run", self.run)

    def sleep(self, seconds):
        self.clock += seconds
        for job in self.jobs.values():
            for t, event in job["steps"]:
                if t <= self.clock and (t, event) not in job["fired"]:
                    job["fired"].add((t, event))
                    if event == "start":
                        open(job["log"], "w").close()
                    elif event == "done":
                        open(job["done"], "w").close()
                    elif event == "end":
                        job["left"] = True

    def run(self, cmd, **kwargs):
        self.calls.append(cmd)
        out = ""
        if cmd[0] == "sbatch":
            job_id = str(1000 + len(self.jobs))
            script = cmd[-1]
            tag = os.path.splitext(script)[0]
            steps = self.timelines[len(self.jobs)]
            self.jobs[job_id] = {"log": tag + ".out", "done": self.done_path, "left": False,
                                 "steps": steps, "fired": set()}
            out = job_id
        elif cmd[0] == "squeue":
            job = self.jobs[cmd[3]]
            out = "" if job["left"] else "RUNNING"
        elif cmd[0] == "sacct":
            out = self.final_state
        elif cmd[0] == "scancel":
            self.cancelled.append(cmd[1])
            self.jobs[cmd[1]]["left"] = True
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")


def _executor(tmp_path, **kwargs):
    return SlurmExecutor(str(tmp_path), str(tmp_path / "jobs"), "#SBATCH --output={output}\n{command}\n",
                         python_cmd=["python"], poll_interval=60, **kwargs)


def _fake(monkeypatch, tmp_path, timelines, **kwargs):
    return FakeSlurm(monkeypatch, timelines, done_path=str(tmp_path / "result.json"), **kwargs)


def _run(fake, ex, tmp_path):
    return ex.run_command(["train.py"], str(tmp_path / "result.json"), "train")


def test_queue_time_does_not_count_against_the_run_timeout(tmp_path, monkeypatch):
    # Queued 5 h, then trains 2 h: well inside a 3 h run timeout.
    fake = _fake(monkeypatch, tmp_path, [[(5 * 3600, "start"), (7 * 3600, "done"), (7 * 3600, "end")]])
    assert _run(fake, _executor(tmp_path, timeout=3 * 3600), tmp_path) is None
    assert fake.cancelled == []


def test_a_job_running_past_the_timeout_is_a_candidate_timeout(tmp_path, monkeypatch):
    fake = _fake(monkeypatch, tmp_path, [[(600, "start"), (10 * 3600, "done")]])
    assert _run(fake, _executor(tmp_path, timeout=3600), tmp_path) == "candidate_timeout"
    assert fake.cancelled == ["1000"]


def test_slurm_wall_time_kill_is_a_candidate_timeout_not_job_lost(tmp_path, monkeypatch):
    fake = _fake(monkeypatch, tmp_path, [[(60, "start"), (5400, "end")]], final_state="TIMEOUT")
    assert _run(fake, _executor(tmp_path, timeout=6 * 3600), tmp_path) == "candidate_timeout"


def test_a_started_job_that_dies_is_job_lost(tmp_path, monkeypatch):
    fake = _fake(monkeypatch, tmp_path, [[(60, "start"), (300, "end")]], final_state="FAILED")
    assert _run(fake, _executor(tmp_path), tmp_path) == "job_lost"


def test_queue_limit_gives_a_scheduler_timeout(tmp_path, monkeypatch):
    fake = _fake(monkeypatch, tmp_path, [[(10 ** 9, "start")]])
    assert _run(fake, _executor(tmp_path, max_queue_seconds=3600), tmp_path) == "scheduler_timeout"
    assert fake.cancelled == ["1000"]


def test_no_queue_limit_waits_for_a_late_start(tmp_path, monkeypatch):
    fake = _fake(monkeypatch, tmp_path, [[(30 * 3600, "start"), (31 * 3600, "done"), (31 * 3600, "end")]])
    assert _run(fake, _executor(tmp_path, timeout=2 * 3600), tmp_path) is None


def test_sbatch_flags_and_excluded_nodes_are_passed(tmp_path, monkeypatch):
    fake = _fake(monkeypatch, tmp_path, [[(60, "start"), (120, "done"), (120, "end")]])
    ex = _executor(tmp_path, sbatch_args=["-t", "3:00:00"], exclude_nodes="nodeA,nodeB")
    assert _run(fake, ex, tmp_path) is None
    sbatch = next(c for c in fake.calls if c[0] == "sbatch")
    assert sbatch[:5] == ["sbatch", "--parsable", "-t", "3:00:00", "--exclude=nodeA,nodeB"]
    assert ["scontrol", "update", "JobId=1000", "ExcNodeList=nodeA,nodeB"] in fake.calls


@pytest.mark.parametrize("exclude", ["", None])
def test_no_scontrol_call_without_excluded_nodes(tmp_path, monkeypatch, exclude):
    fake = _fake(monkeypatch, tmp_path, [[(60, "start"), (120, "done"), (120, "end")]])
    assert _run(fake, _executor(tmp_path, exclude_nodes=exclude), tmp_path) is None
    assert not any(c[0] == "scontrol" for c in fake.calls)
