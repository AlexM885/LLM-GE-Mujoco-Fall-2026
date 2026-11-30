"""src/slurm_submit.sbatch: submit-limit rejections are waited out, not lost."""

import types

from src import slurm_submit

LIMIT_ERR = ("sbatch: error: QOSMaxSubmitJobPerUserLimit\nsbatch: error: Batch job submission failed: "
             "Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)")


class Fake:
    def __init__(self, sbatch_results, queue_counts=()):
        self.sbatch_results = list(sbatch_results)
        self.queue_counts = list(queue_counts)
        self.now = 0.0
        self.calls = []
        self.logs = []

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[0] == "squeue":
            n = self.queue_counts.pop(0) if self.queue_counts else 0
            return types.SimpleNamespace(returncode=0, stdout="\n".join(str(i) for i in range(n)), stderr="")
        rc, out, err = self.sbatch_results.pop(0)
        return types.SimpleNamespace(returncode=rc, stdout=out, stderr=err)

    def sleep(self, s):
        self.now += s

    def clock(self):
        return self.now

    def log(self, *a, **k):
        self.logs.append(" ".join(map(str, a)))

    def submit(self, argv=("sbatch", "job.sh")):
        return slurm_submit.sbatch(list(argv), run=self.run, sleep=self.sleep, clock=self.clock, log=self.log)


def test_submit_limit_rejection_is_retried_until_it_succeeds(monkeypatch):
    monkeypatch.delenv("LLMGE_MAX_USER_JOBS", raising=False)
    fake = Fake([(1, "", LIMIT_ERR), (1, "", LIMIT_ERR), (0, "Submitted batch job 42", "")])
    proc = fake.submit()
    assert proc.returncode == 0 and "42" in proc.stdout
    assert fake.now == 600                   # two 300 s waits
    assert sum(c[0] == "sbatch" for c in fake.calls) == 3


def test_other_sbatch_errors_return_at_once(monkeypatch):
    monkeypatch.delenv("LLMGE_MAX_USER_JOBS", raising=False)
    fake = Fake([(1, "", "sbatch: error: invalid partition specified")])
    proc = fake.submit()
    assert proc.returncode == 1 and fake.now == 0


def test_gives_up_after_the_maximum_wait(monkeypatch):
    monkeypatch.delenv("LLMGE_MAX_USER_JOBS", raising=False)
    monkeypatch.setenv("LLMGE_SUBMIT_MAX_WAIT_SECONDS", "900")
    fake = Fake([(1, "", LIMIT_ERR)] * 10)
    proc = fake.submit()
    assert proc.returncode == 1 and slurm_submit.is_submit_limit_error(proc.stderr)
    assert fake.now == 900


def test_headroom_limit_waits_for_free_slots_before_submitting(monkeypatch):
    monkeypatch.setenv("LLMGE_MAX_USER_JOBS", "40")
    fake = Fake([(0, "Submitted batch job 7", "")], queue_counts=[45, 41, 39])
    proc = fake.submit()
    assert proc.returncode == 0
    assert [c[0] for c in fake.calls] == ["squeue", "squeue", "squeue", "sbatch"]
    assert fake.now == 600


def test_headroom_off_by_default_never_queries_squeue(monkeypatch):
    monkeypatch.delenv("LLMGE_MAX_USER_JOBS", raising=False)
    fake = Fake([(0, "Submitted batch job 7", "")])
    fake.submit()
    assert [c[0] for c in fake.calls] == ["sbatch"]
