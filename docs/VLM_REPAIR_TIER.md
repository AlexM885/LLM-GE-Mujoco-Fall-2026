# Tiers `claude` and `vlmrepair`: a VLM that repairs failing parents

Two extra tiers of `scripts/tiered_run.sh`, with every fixed setting of
[TIERED_RUNS.md](TIERED_RUNS.md) unchanged (Walker2d-v5, XQC, 300k steps x 3 seeds, 32 genes
per generation, 32x32 archive, 10 generations of budget, 2 genes per GPU job, cost cap 2).

| Tier | What it turns on |
|---|---|
| `claude` | The LLM is Claude Opus 5.5, reached through a request spool instead of an LLM server. Nothing else. |
| `vlmrepair` | `claude` + the evidence repair below. |

**Compare `vlmrepair` with `claude`, not with `control`:** `control` uses the team's LLM server, so
a difference between `control` and either of these tiers mixes in the change of LLM.

## The evidence repair

Each gene job films one episode of the gene's best and of its worst training seed
(`LLMGE_GENE_CAPTURE=1`, both tiers, so their gene jobs do the same work). In `vlmrepair`, when a
mutation's parent has trained and scores below `LLMGE_EVIDENCE_BELOW` (3,000: 60% of what the
default configuration scores at 300k steps), the mutation is not done blind. The model is shown

- the whole gene (both functions),
- a plot of the parent's learning curves, one line per seed, against the default's mean,
- 16 frames of each filmed episode (legs recoloured),
- the parent's score, and what the cost cap changed if it shrank the gene,

and rewrites one or both gene functions (`src/llm_mutation.py: evidence_repair`,
`src/mutation_evidence.py`, prompt rules `templates/Mujoco/XQC_ConstantRules_gene.txt`). Every
other mutation, every crossover, and any repair whose answer is missing or invalid goes through the
stock operators unchanged. Mutations of crossover children are stock too: an untrained child has no
evidence.

Why this and not the VLM-written aux reward of the `vlm` tier: on Walker2d with XQC the aux reward
did not change return in paired tests, while the repair did. On 10 genes broken in 9 different ways
(one setting each), children written with this evidence scored +1,538 over children written
without it (95% CI +832 to +2,244, paired t(9) = 4.93, p = 0.0008; 100k steps x 10 seeds); 15 of 20
walked against 2 of 20. The same curves given as a table of numbers did as well as the images
(-66, p = 0.71), so the gain is from feedback about the parent, and the frames are one way to give it.

## The request spool and the relay

With `LLMGE_LLM_SPOOL=<dir>` every LLM call of the run is written as `<dir>/requests/<id>.json`
and waits (up to `LLMGE_LLM_SPOOL_TIMEOUT_SECONDS`, 6 h) for `<dir>/responses/<id>.json`
(`src/llm_utils.py: submit_spool`). No LLM server job is submitted, so all GPU-hours go to genes.
`scripts/llm_relay.py` answers the requests from a machine that has the `claude` CLI and ssh access
to the cluster:

```bash
python scripts/llm_relay.py --host <you>@login-ice.pace.gatech.edu \
    --spool <the spool dir on PACE> --work <a local folder>
```

It keeps every request, the images it sent and the answer under the local folder. While the relay
is down the run waits; it does not skip mutations until a request has waited 6 h.

## Launch

```bash
scripts/tiered_run.sh claude <repeat> --dry-run
scripts/tiered_run.sh claude <repeat>
scripts/tiered_run.sh vlmrepair <repeat>
```

Run names are `cap_claude_r<repeat>` and `cap_vlmrepair_r<repeat>`; the same repeat number gives
both runs the same training seeds. Read them like every tier: `generation_stats.csv`, and for the
repairs the lines `EVIDENCE REPAIR of <parent>` in the mutation job logs
(`run_job_outputs/evolution/`) and the relay's saved requests (`"operator": "repair"`).

## Tier `repair`: the repair on top of the team's own pipeline (added Nov 30)

In `cap_vlmrepair_r1` the repair never fired: with Claude writing every gene and the cost cap on,
1 of 163 trained genes scored below 3,000, and it was never drawn as a parent. Genes written by the
team's LLM (Llama 3.3 70B) fail far more often: 28 of the 195 saved Walker2d genes of the earlier
LLM-GE runs (14%) score below 3,000 at 300k steps. So the tier `repair` is `control` unchanged (the
team's LLM server writes every gene) plus one thing: a mutation whose parent trained and scores below
3,000 is sent instead to Claude with the parent's curves and frames, through the request spool
(`LLMGE_REPAIR_SPOOL`). Compare it with `control` at the same repeat number (same training seeds).
Its gene jobs also film each gene (a minute or two more per job); that changes speed, not results.
