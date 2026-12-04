# Agentic island launch scripts

Submit a job from the repository root on the cluster:

```bash
bash scripts/islands/submit_AgenticIslands.sh /absolute/path/to/cifar10
```

The submission wrapper validates the dataset path and submits `run_AgenticIslands.sh`.
The job script loads CUDA/Anaconda, activates the requested environment, and launches
`run_AgenticIslands.py` using paths resolved from the repository location.

Optional settings include `CONDA_ENV`, `GENERATIONS`, `EPOCHS`,
`POPULATION_SIZE`, `CANDIDATES_PER_CYCLE`, `BATCH_SIZE`, `WORKERS`, and
`INFERENCE_SUBMISSION`. Export these variables before submitting. Use an absolute
dataset path when submitting from another directory.

The two original root shell entry points forward to these scripts. The root
Slurm entry point retains its resource directives for direct `sbatch` submission.

See [the agentic island map](../../docs/AGENTIC_ISLANDS.md) for code and tests.
