# Agentic island file map

This map describes the plural `Asutosh/Agents-Islands` branch and the organization
change based on it. The runner currently trains ExquisiteNetV2 on CIFAR-10.

| Area | Location | Purpose |
| --- | --- | --- |
| Python entry point | `run_AgenticIslands.py` | CLI, classifier evaluator, final archive JSON |
| Cluster submission | `scripts/islands/submit_AgenticIslands.sh` | Dataset validation and Slurm submission |
| Cluster job | `scripts/islands/run_AgenticIslands.sh` | GPU resources, environment, Python launch |
| Data types | `src/islands/models.py` | Candidate, fitness, validation records |
| Island settings | `src/islands/config.py` | Strategies, population sizes, generation controls |
| Coordination | `src/islands/coordinator.py` | Parallel cycles, global archive, migration timing |
| Individual worker | `src/islands/worker.py` | Parent choice, validation, evaluation, population retention |
| Code generation | `src/islands/generation.py` | Legacy LLM mutation/crossover adapter |
| Migration policy | `src/islands/migration.py` | Migrant selection from the global archive |
| Pareto archive | `src/islands/archive.py` | Global nondominated candidates |
| Code validation | `src/islands/validation.py` | Source syntax and expected model structure |
| Regression checks | `tests/test_island_migration.py` | Parent choice and ancestry using fake evaluation |
| Prompt templates | `templates/FixedPrompts/`, `templates/CrossOver/` | Mutation and crossover instructions |
| Existing checkpoint islands | `islands.py`, `islands_wrapper.py` | Earlier checkpoint-based implementation |

## Follow a run

Submission wrapper → Slurm job → Python entry point → coordinator → workers →
generation, validation, evaluation → archive update → scheduled migration.

The Python entry point remains at the root for existing imports and commands.
The package already groups implementation modules under `src/islands/`.
Root shell wrappers support existing launch commands and forward to the grouped scripts.

## Local verification

```powershell
py -m pytest --noconftest tests/test_island_migration.py -q
py run_AgenticIslands.py --help
```

These checks exercise the fake-evaluation tests and CLI parsing. Real training
requires the dataset, inference environment, and cluster resources. The legacy
generator's inference flags should be checked against the operator CLIs before
a production run.

## Related work

Migration event logging and offspring lineage changes were developed on
`feature/migration-tracking`. They require their own integration into the plural
branch and are outside the base represented by this map.
