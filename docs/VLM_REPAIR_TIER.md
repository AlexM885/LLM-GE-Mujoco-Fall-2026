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

## Tier `repair`: the repair on top of the team's own pipeline, with an open-weight VLM

The team may only use open-weight models, so this is the tier to run. It is `control` unchanged
(the team's Llama 3.3 70B server writes every gene, same settings) plus one thing: a mutation whose
parent trained and scores below 3,000 is sent to **Gemma 3 27B** (Google, open weights) with the
parent's learning curves as a plot and as numbers, its score, and 16 frames each of its best and
worst seed, and the model rewrites one or both gene functions (`src/llm_mutation.py:
evidence_repair`, `src/repair_vlm.py`). Any failed or invalid repair falls back to the stock
mutation. Compare `repair` with `control` at the same repeat numbers (same training seeds), e.g.
with `analysis/scripts/tier_stats.py`.

Gemma is called on OpenRouter (`LLMGE_REPAIR_API=openrouter`, one pinned provider,
`LLMGE_REPAIR_PROVIDER`, default `parasail`, no fallbacks; DeepInfra's Gemma 3 27B endpoints on OpenRouter do not accept images), straight from the mutation job: PACE
compute nodes reach the internet, so no GPU and no extra job are needed. Each call costs a fraction
of a cent (about 12k tokens at about $0.08 per million). Put an OpenRouter key in
`~/.config/openrouter_key` (`chmod 600`) on PACE, or point `LLMGE_REPAIR_KEY_FILE` at it. Every
call is kept under `<run>/repairs/` (request, plot, answer). `scripts/vlm_spool_server.py` can
instead serve the same model from a PACE GPU (`scripts/vlm_spool_server.sbatch`).

Why numbers as well as images: the open VLMs we tested (Gemma 3 27B, LLaVA-NeXT-Video 7B,
Perception-LM 8B) answered the same on real, shuffled and black frames in our perception probe, so
the frames alone are unlikely to carry the diagnosis; the curves as numbers carry it for a
strong model.

Why the tier exists at all: genes written by the team's LLM fail often enough for a repair to
matter: 28 of the 195 saved Walker2d genes of the earlier LLM-GE runs (14%) score below 3,000 at
300k steps.

## Choosing the open-weight VLM (cheap check, Dec 2)

The 160 repair prompts of the earlier repair test (10 fault-injected parents x 4 draws x 4 arms:
no evidence, score line, score + curves as numbers, score + plot + frames) were replayed through
allowed open models on OpenRouter (`scripts/vlm_spool_server.py --replay`, scored with
`scripts/repair_replay_analyze.py`: does the child move the faulty setting back?).

With the original prompt (a randomly drawn focus), no open model used the evidence; they make the
edit the focus names:

| model | with evidence | without |
|---|---|---|
| Gemma 3 27B, plot + 32 frames | 2/40 | 0/40 |
| Llama 4 Maverick, plot + 2 frame grids | 4/40 | 1/40 |
| Llama 3.3 70B, curves as numbers | 4/40 | 6/40 |
| gpt-oss-120b, curves as numbers | 7/40 | 4/40 |

Two changes to the repair prompt: no random focus ("find the setting most likely to cause the failure
and change it"), and the default XQC configuration shown for comparison.

| prompt | model | with evidence | without | McNemar p |
|---|---|---|---|---|
| no focus | Maverick, plot + grids | 23/40 | 22/40 | 1.0 |
| no focus | gpt-oss-120b, numbers | 31/40 | 29/40 | 0.69 |
| no focus + default | **Maverick, plot + grids** | **32/40** | **23/40** | **0.004** |
| no focus + default | gpt-oss-120b, numbers | 40/40 | 40/40 | 1.0 |

gpt-oss mostly copies the default (27 of 40 children with evidence are the default configuration);
Maverick changes about 3 settings and keeps half of the parent's own non-default settings (4 of 40
children are the default). The tier therefore uses Maverick with plot + frame grids, no focus, and
the default shown. Gemma 3 27B's endpoints on DeepInfra take no images; Maverick's provider takes at
most 10 images per prompt, hence one 4x4 grid per filmed episode.

## Which part of the evidence the open VLM uses (Dec 5)

Same 40 repair prompts (no focus + default shown), Llama 4 Maverick, only the evidence changed;
paired with "no evidence" on the same broken gene and draw (exact McNemar).

| evidence | setting moved back | vs no evidence |
|---|---|---|
| none | 23/40 | |
| plot + frame grids (the tier's setup) | 32/40 | p = 0.004 |
| plot + **black** frame grids | 31/40 | p = 0.008 |
| plot only | 28/40 | p = 0.18 |
| frame grids only (no plot) | 27/40 | p = 0.22 |
| curves as numbers, no image | 33/40 | p = 0.002 |

Mistral Small 3.2 24B (open VLM, plot + frame grids): 20/40 with evidence against 25/40 without
(p = 0.27).

Reading: the repair works through the learning-curve information. Black frames do as well as real
ones, and the curves as numbers do best, so the frames add nothing for an open model; this agrees
with the perception probe (open VLMs answer the same on real, shuffled and black frames). The tier
keeps plot + frames as launched; a numbers-only version would serve as well.

Trained scores of these repairs (100k steps x 10 seeds) could not be obtained in time: the account's
GPU and CPU jobs were not starting, and CPU training runs at about 9 s per step (a gene would take
more than 200 h). The 28 child genes and a one-command submit script are packaged for another
account (repair_check_bundle).
