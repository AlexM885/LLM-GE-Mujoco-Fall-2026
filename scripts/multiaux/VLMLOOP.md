# VLM in the loop: a mutation operator that sees how the parent trained and moves

Goal: a multi-generation LLM-GE run on Walker2d (XQC genes) with a vision-language
model inside the loop that ends ahead of a matched run without it (same
starting population, same evaluation budget). It does not have to show that
pictures beat a telemetry table of the same rollout, and one pair of runs is
not a significance test. This file was written before any output of the test
or the runs below existed.

## Hypothesis

LLM-GE's mutation is blind. The model that rewrites a gene sees the gene's
settings and nothing about what those settings did: not whether the parent
learned, stalled, collapsed or fell. So its edits follow its priors (more
updates per step, wider critic, larger batch) whatever the parent's problem is.

A model that is shown the parent's learning curves and frames of its trained
policy can tell a parent that fails from one that works and aim the edit at the
failure. Per mutation that should give a better child on average, most of all
for weak parents; over generations better children should give a better archive.

Evidence so far (mutator pilot, `MUTATOR.md`, re-read at the loop's budget of
100,000 steps, 10 seeds per child): children written with the parent's curve
and clip in view scored +332 against their parents on average (5 of 8 above),
children written from the settings alone -499 (3 of 8). The gap comes mostly
from the weak parent (G2: +1,414 against -1,071) and from blind edits that
slowed a good parent (G4: -286 against -1,238). Limits: 4 hand-picked parents,
8 children per arm, the 100k reading is post hoc (at 50k the order is reversed:
-311 against -133), and the pilot's evidence came from one 300k-step seed.

## The operator and its two arms

The loop is the team's `run_improved.py` (MAP-Elites archive on foot contact,
10 x 10 cells, uniform parent selection, LLM crossover p 0.35, LLM mutation p
0.8, seed gene `sota/XQC/llmge/network.py`), with three settings that are the
same in both arms:

- **LLM = Claude Opus 5.5 through a request spool** (`LLMGE_LLM_SPOOL`,
  `src/llm_utils.py: submit_spool`, answered by `scripts/multiaux/llm_sidecar.py`
  with `claude -p`, effort high, no tools, one fixed system prompt). The open
  VLMs that fit on PACE fail the perception probe (`RESULTS.md`), and an LLM
  server job would take half of the account's GPU run-minute cap.
- **Gene-scope mutation** (`LLMGE_MUTATION_SCOPE=gene`): the stock prompt
  templates, but the model sees both chunks of the gene and may rewrite one or
  both (`templates/Mujoco/XQC_ConstantRules_gene.txt`, which also states the
  training budget and the time limit). The stock operator shows one random chunk.
- **A random focus per mutation** (`MUTATION_FOCI` in `src/llm_mutation.py`):
  one of seven groups of settings (network size, normalisation and structure,
  learning rates, target and policy updates, exploration, replay ratio and
  batch, regularisation), drawn uniformly, with the sentence "Make your change
  there, unless evidence shown above about how this gene trains and moves
  points to a different cause of its limits; without such evidence, stay with
  the focus." It does what the stock operator's random chunk does, in finer
  steps. Added after the first launch of generation 0 was stopped before any
  gene had trained: without it Claude wrote the same edit (updates_per_step
  2 -> 3) in 9 of 10 children of the seed; with it, 10 trial mutations of the
  seed gave 9 different genes. The text arm never has evidence, so it follows
  the focus; the vlm arm may leave it when the evidence says so.
- **Every gene job films its best and worst seed** (`LLMGE_GENE_CAPTURE=1`), so
  jobs cost the same in both arms. 10 seeds x 100,000 steps per gene, 10
  evaluation episodes per seed; fitness = mean final return over the seeds.

| arm | `LLMGE_MUTATION_EVIDENCE` | what the mutation prompt adds |
|---|---|---|
| text | none | nothing |
| vlm | vlm | image 1: plot of the parent's evaluation return during training, one line per seed, their mean, and the default configuration's mean as a dashed reference; images 2-17 and 18-33: 16 frames (steps 400-520, 64 ms apart, legs recoloured; the last 16 before a fall if the episode ends earlier) of one episode of the parent's best and of its worst seed; one paragraph saying what each image is, the parent's score, and each filmed episode's length (`src/mutation_evidence.py`) |

Crossover is text-only in both arms. A parent without evidence (the untrained
seed gene, a failed capture) is mutated text-only in the vlm arm too. So the
arms differ in one thing: whether a mutation sees evidence about its parent
(and so whether the clause that lets it leave the focus can ever apply).
What the evidence adds is a mix of pictures (frames, plot) and the numbers
written into the paragraph; this design does not separate them.

## Step 1: one-step test (the check before the long run)

Parents: every valid gene of generation 0 of the run `vl_gen0` (10 genes
created from the seed gene by the text operator, trained at the loop's budget).
For each parent, 2 draws; draw d of parent i (parents sorted by id, i from 0)
uses stock template `((i + 2 d) mod 4) + 1` and focus number `(i + 3 d) mod 7`
in both arms. Each (parent, draw) is
mutated once per arm with exactly the loop's operator code
(`src/llm_mutation.py`), giving up to 20 pairs of children. Every child trains
like a gene of the loop (`gene_eval.sbatch`: 10 seeds, 100,000 steps).

Outcome: D = mean over pairs of (fitness of the vlm child - fitness of the text
child). A pair whose two children are the same gene counts as 0. A child that
is not written or does not train is scored as its parent (the loop would keep
the parent); such cases are reported per arm.
Test: exact sign-flip permutation over the pairs, one-sided.

Decision, fixed now:
- **Go** (launch the full runs): D >= +250 and one-sided p <= 0.10.
- **Extend once** (2 more draws per parent, same rule on all pairs): D > 0 but
  the rule is not met.
- **Stop** (this idea is not run; next idea): D <= 0, or the rule is still not
  met after the extension.

Also reported: mean child - parent per arm, share of children above their
parent, and the per-parent breakdown.

## Step 2: the matched runs

Both arms start from the generation-0 checkpoint of `vl_gen0`
(`FROM_RUN=vl_gen0`), then run 8 more generations of 10 offspring each.

    LLMGE_NUM_GENERATIONS=1 scripts/multiaux/launch_vlmloop.sh text vl_gen0 1
    FROM_RUN=vl_gen0 scripts/multiaux/launch_vlmloop.sh text vl_text_r1 2
    FROM_RUN=vl_gen0 scripts/multiaux/launch_vlmloop.sh vlm  vl_vlm_r1  2

Read-out, fixed now:
1. Offspring quality: mean fitness of all offspring that trained, generations
   1-8, per arm (and per generation).
2. Final archive on the loop's own numbers: best elite, mean of the top 5
   elites, QD score, filled cells.
3. Final archive on fresh seeds: each arm's top 5 elites retrained on 10 new
   seeds (100-109); mean per arm. The loop's own numbers favour whichever
   gene had a lucky evaluation, in both arms; this removes that.

"Ends ahead" = the vlm arm is higher on 3 and on 1. One pair of runs: a lead is
reported with its size and the seed-to-seed spread, not as a significance claim.

## Step 1 result (2026-11-14): no effect on healthy parents, design dropped

`onestep_analyze.py`, 20 pairs (32 distinct children trained; 9 pairs are the
same gene in both arms or clones of the parent). Parents: the 10 genes of
`vl_gen0`, 2,784 to 3,981.

| | text arm | vlm arm |
|---|---|---|
| child - parent, mean | +63 | +85 |
| children above their parent | 7 of 20 | 8 of 20 |
| children that hit the time limit (scored as parent) | 2 | 3 |

D = mean(vlm child - text child) = **+22** (sd 384, se 86; vlm ahead in 5
pairs, behind in 6, equal in 9); one-sided sign-flip p = 0.40.

- **Decision.** The rule's "extend once" branch applies literally (D > 0, rule
  unmet). Not extended: to reach +250 over 40 pairs the next 20 would have to
  average about +480, more than five standard errors from what these 20 showed.
  Recorded as a deviation; the design that starts from `vl_gen0` is not run.
- **Why nothing moved.** Every parent was healthy, so the evidence had no
  failure to show. The model still named one each time (ordinary seed-to-seed
  swings read as instability) and made stabilising edits; the text arm made
  speed-up edits; neither is distinguishable from the other within the scoring
  noise (the largest pair differences are +930 and -828, each about one
  standard deviation of a difference between two 10-seed scores).
- **Dead settings.** `temp_lr` and `weight_decay` do nothing in this XQC code
  (the temperature is stepped with `actor_lr`; weight decay is masked off
  weight-normalised layers): three genes that differ from the default only in
  them score exactly 2,784.3, which is therefore the default's score on seeds
  0-9 (its 40-seed mean on other seeds is 3,722). Five of the 40 children were
  such clones. For everything after this test the "regularisation" focus is
  removed, `temp_lr` is dropped from the "exploration" focus (6 foci), and
  rule 8b tells the model that the two keys have no effect; rule 12 now says
  which settings exceed the time limit (4 updates per step with batch 512 or
  with 1024-wide critic layers did).

## Idea 2: the same operator where parents fail (continue from the team's population)

Written on 2026-11-14 with 17 of the 20 pairs of the first test in (D = +20,
se 101: no effect), before any child of the population below had been written.

What the first test showed about why: generation 0 made by Claude from the seed
gene holds only healthy genes (2,784 to 3,981), so the evidence had no failure
to find. In every prompt the model read the ordinary seed-to-seed swings of the
curves as instability and answered with stabilising edits (lower learning
rates, slower targets, larger batches), where the text arm made speed-up edits;
the children differ by less than the scoring noise (a 10-seed score has sd
about 490). The hypothesis says evidence pays where parents fail, and the
pilot's gain came from a failing parent. Two changes follow:

1. **Starting population from the team's own LLM-GE runs.** 10 genes drawn
   with a seeded generator, without looking at returns, from the 195 Walker2d
   genes those runs saved (`make_pop0.py`, seed 20261113), fed to a controller
   as its generation 0 (`spool_canned.py`) and trained at this loop's budget:
   run `vl_pop0`. In that population 29% of genes scored below 1,500 after
   100k steps (one seed) and a gene differs from the seed in a median of 6
   settings: this is what an LLM-GE archive looks like after a while, and it
   is where a blind operator has no way to know what is wrong.
2. **A calibrated plot** (`LLMGE_EVIDENCE_REFERENCE=seedref`, set in both
   arms): behind the parent's curves, ten single seeds of the unmodified
   default configuration (run `seedref`) as thin grey lines, the default's
   40-seed mean as before, and the sentence "Single seeds of the default also
   swing between evaluations: judge this gene against the grey lines, not
   against a smooth curve."

Everything else is as above (same operator, focus, budget, model, arms).

### Check before the runs

One-step test on every valid gene of `vl_pop0`, draw 0 only (10 pairs), template
`(i mod 4) + 1` and focus `i mod 6` by parent index, same scoring. Rule, fixed now: **Go** if
D >= +250 and one-sided sign-flip p <= 0.10. **Extend once** (draw 1) if D > 0
but the rule is not met. **Stop** if D <= 0, or the rule is still unmet after
the extension.

### Runs and read-out

    FROM_RUN=vl_pop0 LLMGE_EVIDENCE_REFERENCE=seedref scripts/multiaux/launch_vlmloop.sh text vl_text_p1 2
    FROM_RUN=vl_pop0 LLMGE_EVIDENCE_REFERENCE=seedref scripts/multiaux/launch_vlmloop.sh vlm  vl_vlm_p1  2

8 generations after generation 0. Read-out as in step 2 above, with two
additions: the mean fitness of the final archive's elites, and the share of
offspring that score at least 3,000. What to expect, said in advance: the arms
should differ most in offspring quality (item 1) and in the archive's mean,
because the vlm arm should turn failing parents into working children; the
best gene and the top 5 are limited by scoring noise in both arms (differences
between working configurations are a few hundred, the noise of one score is
about 490), so those may be close. "Ends ahead" is claimed per item, each with
its number; a lead in offspring quality with the top 5 not behind on fresh
seeds is the minimum I will call ahead.

### Note on the rule, added while the check was training (2026-11-14)

Written with 4 of 18 pairs scored (two the same gene in both arms, two healthy
parents at -284 and -825) and none of the four failing-parent pairs scored.
What I can already see of those: the vlm child that restores batch norm
(`opV04d0`, the vlm child of three of the four pairs) scored 3,271 against its
parent's 370; the text children of draw 0 are flat near 400 at 50-60k steps;
the text child of one draw-1 pair also restores batch norm (its random focus
was the network structure).

The sign-flip test was a poor choice for this hypothesis. If the effect sits in
the failing parents, as the hypothesis says, there are at most 4 such pairs
among 18 and the rest are noise of about +-650 each: the test then returns p
between roughly 0.03 and 0.12 even when every failing-parent pair is +2,900,
because it only asks how often random signs do as well. So the p clause can
miss by chance on the 14 noise pairs.

Handling, fixed before those pairs are scored: the read-out reports D and p as
planned, and separately the failing-parent pairs (parent below 1,500) and the
healthy-parent pairs. If D >= +250 but p > 0.10 after both draws, the gate is
reported as **not met on p**, and the runs are still launched provided the
failing-parent pairs show the predicted effect (vlm child above text child by
more than 1,500 wherever the text child is not itself a repair) and the
healthy-parent pairs average within one standard error of zero or above. If D
< +250, or the failing-parent pairs do not show it, the idea is stopped.

### Result of the check (2026-11-14, 14 of 18 pairs scored): evidence for every parent is stopped

`onestep_analyze.py` on `vlmloop/onestep_pop0` (parents: the 9 valid genes of
`vl_pop0`, 370 to 5,134; two of them are the same failing configuration, batch
norm off with layer norm and skip connections on). The four pairs still
training are named below; the final table is appended when they finish.

| pairs | n | vlm child - text child |
|---|---|---|
| failing parents (370), scored so far | 2 | +2,901 and +2,901 (the text children hit the time limit, still flat: 716 and 380 at 87.5k steps) |
| failing parents, still training | 2 | vlm children scored 3,271 and 4,458; one text child is at 591 after 62.5k steps, the other is itself a repair (its random focus was the network structure) and is at 3,665 |
| healthy parents | 11 | mean -211 (se 144); vlm ahead by more than 1,500 in none |
| all | 14 | D = +130 (se 349), sign-flip p 0.36 |

- **Failing parents.** In all four mutations the vlm arm left its random focus,
  named the cause from the evidence (every seed flat near 370, the walker
  leaning and falling in the frames, batch norm switched off) and restored
  batch norm; the two children trained so far score 3,271 and 4,458. The text
  arm changed what its focus named (temperature, replay ratio, learning
  rates) and stayed flat, except once when the focus was the network structure.
- **Healthy parents.** No gain, and a lean toward loss: with the curves in view
  the model still answers swings and late dips with cautious edits (halving the
  replay ratio, lower learning rates), and at 100k steps those cost a little.
  Together with the first test (+22, se 86, 20 pairs) the estimate is about
  -60 (se 75): nothing, bought with wasted care.
- **Rule.** By the note above, D >= +250 is not secured and the healthy-parent
  pairs are more than one standard error below zero: the operator that shows
  evidence for every parent is **stopped**.

**Final table (all 18 pairs).** D = **+229** (sd 1,464, se 345; vlm ahead in 5
pairs, behind in 8, equal in 5), one-sided sign-flip p = 0.26. Children scored
as their parent after hitting the time limit: text 3, vlm 1.

| pairs | n | vlm child - text child |
|---|---|---|
| failing parents (370) | 4 | +2,901, +2,901, +3,763 and -1,661; mean +1,976 (se 1,229) |
| healthy parents | 14 | mean -270 (se 120); 5 pairs are the same gene in both arms |

The four vlm children of failing parents are two repairs, scoring 3,271 (used
in three pairs) and 4,458. The text children: two hit the time limit still
flat, one scored 696, and the one whose focus happened to be the network
structure also restored batch norm and scored 4,932, above the vlm child of
that pair (-1,661). On healthy parents the evidence cost about a quarter of a
standard deviation of a score, more than two standard errors from zero in this
test; with the first test's 20 pairs the pooled estimate is about -100 (se 70).
The stop for "evidence for every parent" stands.

## Idea 3: triage (evidence only for parents that fail)

Decided with 10 of 18 pairs scored, written here with 14.

**Operator.** As before, plus `LLMGE_EVIDENCE_BELOW=2250`: the vlm arm shows
the evidence only when the parent's score is below 2,250 (the default's
40-seed mean, 3,722, minus three standard deviations of a 10-seed score, 490).
For a parent at or above it the vlm arm's request is the text arm's, word for
word, with no images. So the arms differ only on parents that clearly
under-perform the default.

**Hypothesis.** On working parents the two arms are now the same operator. On
failing parents the vlm arm repairs and the text arm mostly cannot, so over a
run the vlm arm wastes fewer evaluations on genes that do not walk.

**Evidence before the run** (existing results, no new test): the failing-parent
pairs above are exactly what the triage operator does for failing parents (4
of 4 repairs written, scoring 3,271 and 4,458, against 1 lucky repair in 4 for
the text arm, which scored 4,932); for every other parent the arms are equal by construction. Its
limits: one failing configuration, twice (the pilot's failing parent, too-wide
networks stuck standing, was a different failure repaired by a similar
operator); a parent between about 1,500 and 2,250 has been tested once (same
child in both arms).

**Runs.** Both arms from generation 0 of `vl_pop0` (archive: three cells, their
elites 5,134, 4,162 and the failing 370), 8 more generations of 10 offspring:

    export LLMGE_EVIDENCE_REFERENCE=seedref LLMGE_EVIDENCE_BELOW=2250 FROM_RUN=vl_pop0
    scripts/multiaux/launch_vlmloop.sh text vl_text_t1 2
    scripts/multiaux/launch_vlmloop.sh vlm  vl_vlm_t1  2

(the text arm ignores both variables; they are set so the run identities match).

**Mutation-only, in both arms** (`LLMGE_CROSSOVER_PROB=0`). The runs were
first launched with the team's crossover (p 0.35) as `vl_text_t1` /
`vl_vlm_t1` and stopped within minutes, in generation 1, before any gene had
trained: the loop applies crossover first and mutation second, so most
mutations took an untrained crossover child as their input, which has no
rollout to show; the vlm arm sent no image in the whole generation. Without
crossover every new gene is a mutation of a trained archive elite, which is
the case the one-step tests measured. The stopped runs' directories are kept
as `*_aborted`; the relaunched runs are `vl_text_m1` / `vl_vlm_m1`:

    export LLMGE_EVIDENCE_REFERENCE=seedref LLMGE_EVIDENCE_BELOW=2250 FROM_RUN=vl_pop0 LLMGE_CROSSOVER_PROB=0
    scripts/multiaux/launch_vlmloop.sh text vl_text_m1 2
    scripts/multiaux/launch_vlmloop.sh vlm  vl_vlm_m1  2

**Read-out, fixed now.** (1) Offspring: mean fitness of the offspring that
trained, generations 1-8, and the share of offspring scoring at least 3,000.
(2) Final archive on the loop's numbers: mean fitness of the elites, QD score,
cells, best, mean of the top 5. (3) The top 5 elites of each arm retrained on
seeds 100-109. Expected, said in advance: the vlm arm ahead on (1) and on the
archive's mean; best and top 5 within scoring noise of each other, because on
working parents the arms are the same operator and the scoring noise (sd about
490) is larger than the differences between working genes. Each item is
reported with its number; "ends ahead" is claimed only for the items where it
holds.

## Result of the matched runs (2026-11-15)

`vl_text_m1` and `vl_vlm_m1`: same generation 0 (`vl_pop0`), 8 generations each,
mutation-only, triage at 2,250. Read with `vlmloop_analyze.py`; per-mutation
outcomes from the sidecar's request log joined to the gene logs. One pair of
runs: the differences are reported with their size, not as significance claims.

### Read-out

| | text | vlm |
|---|---|---|
| **(1) Offspring, generations 1-8** | | |
| new genes evaluated | 63 | 67 |
| trained | 52 | 63 |
| hit the time limit (no score) | 11 | 4 |
| mean fitness of those that trained | 3,166 (sd 1,474) | **3,670** (sd 599) |
| scoring at least 3,000 | 38 (60% of evaluated) | **57 (85%)** |
| scoring below 1,500 | 10 | **0** |
| **(2) Final archive, the loop's own numbers** | | |
| cells | 9 | 6 |
| elites below 1,500 | 5 | 1 |
| mean fitness of the elites | 2,280 | **3,774** |
| QD score | 20,524 | **22,646** |
| best | 5,134 | 5,134 (the same generation-0 gene) |
| mean of the top 5 elites | 3,813 | **4,455** |
| **(3) Top 5 elites on fresh seeds (100-109)** | 3,460, 4,319, 3,781, 4,307, 419: mean 3,257 | 3,460, 4,266, 3,791, 3,656, 3,993: mean **3,833** |

Per generation (new genes trained / mean fitness): text 9/3,783, 8/3,541,
7/3,320, 4/3,423, 6/1,754, 5/3,593, 5/3,202, 8/2,606; vlm 6/3,733, 8/3,509,
8/3,568, 9/3,767, 9/3,743, 7/3,613, 7/3,291, 9/4,033.

### Where the difference comes from

| mutations whose parent scored | | text | vlm |
|---|---|---|---|
| below 2,250 (failing) | mutations | 20 | 13 (all 13 with evidence) |
| | children that trained | 12 | 13 |
| | their mean fitness | 922 | **3,706** |
| | at least 3,000 / below 1,500 | 2 / 10 | **11 / 0** |
| | hit the time limit | 8 | 0 |
| 2,250 or above | mutations | 43 | 54 |
| | children that trained, mean | 40, 3,840 | 50, 3,661 |
| | at least 3,000 | 36 | 46 |

- **All of the gain is repair.** Every time the vlm arm drew a failing parent it
  saw ten flat curves and a walker tipping over, said so, and restored batch
  norm whatever its random focus was; all 13 children walk (2,162 to 4,460).
  The text arm changed what its focus named; 2 of its 20 children walk (the
  two times the focus was the network structure), 10 fail and 8 never finished.
- **On working parents the arms are the same operator** and score the same
  (3,840 against 3,661: a difference of 179 with a standard error near 130).
- **The failures compound in the text arm.** Its failing children take new
  cells of the archive (5 failing elites of 9 at the end), parents are drawn
  uniformly over cells, so more and more of its mutations start from a gene
  that cannot walk: generation 5 averaged 1,754.
- **The top end did not move in either arm.** The best gene of both archives is
  the generation-0 gene that scored 5,134, and on fresh seeds it scores 3,460:
  its lead was luck. The four best cells of each arm are within noise of each
  other on fresh seeds (text 3,460, 4,319, 3,781, 4,307: mean 3,967; vlm 3,460,
  4,266, 3,791, 3,656: mean 3,793; a 10-seed score has sd about 490). The vlm
  arm's lead in (3) is its fifth cell, a working walker (3,993) where the text
  arm's fifth cell holds a failing gene (419).

### What this does and does not show

- It shows a multi-generation LLM-GE run with a VLM in the loop ending ahead of
  its matched run on offspring quality, on the archive (QD score, mean elite,
  working cells) and on the top 5 retrained on fresh seeds, with the best
  single gene tied.
- The size: about +500 mean return per offspring (standard error near 220),
  25 points more of the evaluations producing a working walker.
- One pair of runs, one failure family (batch norm switched off, which came
  with the starting population and which the text arm kept propagating). The
  pilot's failing parent (too-wide networks stuck standing) was a different
  failure repaired by a similar operator; nothing else was tested.
- **The 13 repairs are one gene.** The starting population held one failing
  configuration (`...OkYDP2`, 370, layer norm in place of batch norm; `...RTqQ4E`
  is the same configuration in the same cell). The vlm arm drew it 13 times
  and made the same diagnosis 13 times; its repaired children landed in other
  cells, so the failing gene stayed an elite and kept being drawn. The text
  arm drew it 3 times (335, 380, one timeout); the other 17 of its 20
  failing-parent mutations start from that gene's failing descendants
  (`...cK6wwV` 9 times, `...mmvLQm` 4, three others 4). So this is one
  diagnosis repeated, not 13 independent ones.
- **The text arm is told nothing about how the parent performs**, not even its
  score. The contrast is therefore "performance feedback" against "none", and
  the cheapest control (one line: this gene scores 370, the default scores
  about 3,700) was not run. The fix follows from that line plus the code
  (layer norm where XQC has batch norm), so it may well be enough.
- Not separated: pictures against numbers. The evidence is a plot, 32 frames
  and one paragraph with the scores, and the diagnoses cite both the curves and
  the frames. A telemetry table of the same rollout might do as well; the
  mutator pilot found no difference between the two (`MUTATOR.md`).
- Same LLM in both arms (Claude Opus 5.5), mutation-only, triage threshold
  2,250, 10 x 10 foot-contact archive, 10 seeds x 100k steps per gene: the
  result is for this configuration.
- Cost of the two runs' LLM calls: 130 requests, 13 with images (429 images),
  about 5 US dollars at list price.

## Evidence parts: what triggers the repair? (2026-11-20, written before any answer)

The matched runs left one question open: the text arm was told nothing about
how the parent performs, so the vlm arm's 13 repairs may need only the score.
`scripts/multiaux/repair_edit_test.py` re-asks the mutation of the failing
parent (`...OkYDP2`, 370) on this machine, with the run's own prompts (12
draws: every focus the run drew, twice) and the evidence block cut down:

| arm | evidence in the prompt |
|---|---|
| N | none (the run's text arm) |
| S | the gene's score and the default's score (about 3,722), two sentences |
| C | S + every seed's evaluation returns as a table of numbers |
| P | S + the learning-curve plot (1 image) |
| F | S + the 32 frames of the best and the worst seed |
| V | the run's prompt unchanged (plot + frames) |

Outcome, read from the returned code, no training: the child switches batch
norm back on. In the runs every child that did so walks (13 of 13) and the
text arm's children that did not, fail.

Hypothesis: knowing that the parent fails is enough. Predictions: N restores
in at most 3 of 12; S in at least 9 of 12; V in at least 11 of 12; S and V do
not differ (Fisher exact). If S stays at 6 or below while V repairs, the
curves or the frames carry the diagnosis, and C, P, F say which. Limits known
in advance: one parent, one failure, edits not trained; the generalisation to
other broken genes needs the cluster (fault-injection test, below).

### Evidence parts, result of the first round (2026-11-20)

72 answers (12 draws x 6 arms, Claude Opus 5.5, about 3.5 US dollars at list
price), read with `repair_edit_test.py --report`.

| arm | evidence | batch norm restored |
|---|---|---|
| N | none | 2 of 12 |
| S | score + default's score | 5 of 12 |
| C | S + curves as numbers | 12 of 12 |
| P | S + curve plot | 12 of 12 |
| F | S + frames | 12 of 12 |
| V | the run's prompt (plot + frames) | 12 of 12 |

Fisher exact, two-sided: V vs N p = 0.0001; V, C, P, F vs S each p = 0.0046;
S vs N p = 0.37; P vs C p = 1.

- **The prediction was wrong: the score line is not enough.** S restores in 5
  of 12 (predicted at least 9), and 2 of those 5 are the draws whose focus is
  the network structure, which N restores too. Several S answers name the
  missing batch norm and still change what the focus says ("Without per-seed
  training curves this is a guess").
- **Any detailed evidence is enough.** The curves as numbers, the curves as a
  plot, and the frames without any curve each restore in 12 of 12, whatever
  the focus.
- **Numbers and picture of the same curves do the same** (C = P).
- N reproduces the run's text arm: it restores only when the focus is the
  network structure (2 of 2), never otherwise (0 of 10).

### Second round: frames or their captions? (written before any answer)

Arm F's captions are text telemetry: each seed's final return, and that the
episode "ended in a fall after 290 steps". Three more arms, same 12 draws:

| arm | evidence |
|---|---|
| K | S + the captions as sentences, no image |
| B | F with every frame replaced by a black image |
| X | S + the frames with a neutral caption (which seed, nothing on return or outcome) |

Predictions: K and B restore in at least 9 of 12 (the captions say the walker
falls), so F's 12 of 12 does not show that the frames were read. X is the test
of vision: X clearly above S (5 of 12) means the images alone carry the
information; X at S's level means they do not.

## Repair test on broken genes of several kinds (2026-11-20, written before any parent was trained)

Everything so far rests on one broken gene. This test makes more, the way a
mutation could: `make_faults.py` takes two genes that train well (A =
`...TIFH2W`, 4,162, near the default; B = `...hW6R1L`, 3,997, several
non-default settings) and changes one setting to a legal but harmful value, 14
faults per base (batch norm off, layer norm for batch norm, weight norm off,
actor or critic learning rate at 1e-2 or 1e-6, initial temperature 10, tau 1,
policy delay 10, 8-unit actor, 16-unit critic, batch size 16, final learning
rate 1e-2). The 28 parents train like any gene (10 seeds x 100k steps, with
capture). Whether a fault breaks training is not assumed: the test keeps the
parents that score below 2,250 (the triage threshold), at most 10, one per
fault first (`repairtest.sbatch`).

Each kept parent is mutated with the loop's operator, 4 draws per arm, same
stock template and focus in every arm of a draw:

| arm | evidence in the prompt |
|---|---|
| N | none |
| S | the parent's score and the default's score |
| C | S + every seed's evaluation returns as numbers |
| V | S + curve plot + frames of the best and worst seed |

Outcomes, fixed now:
1. **Edit** (all 16 children per parent, no training): the child moves the
   faulty setting back. Booleans and layer lists: equal to the base's value
   (lists: total units nearer the base's than the fault's, on a log scale);
   numbers: nearer the base's value than the fault's on a log scale.
2. **Score** (the first 2 draws of every arm are trained, 10 seeds x 100k
   steps): the child scores at least 3,000; and child minus parent. A child
   that hits the time limit counts as not repaired, with its parent's score.

Contrasts: V vs N (does evidence repair), C vs V (numbers against pictures),
S vs C and S vs V (is one line enough). Tested by permuting arm labels within
parent and draw; the per-fault table is reported whatever the tests say.
Predictions from the one-gene test: N reverts only when its focus happens to
name the faulty setting (about 1 draw in 6); C and V revert in most draws and
do not differ; S lies between.

### Second round, result (2026-11-20)

36 more answers (same 12 draws; about 2.3 US dollars).

| arm | evidence | batch norm restored |
|---|---|---|
| S | score + default's score (first round) | 5 of 12 |
| K | S + captions as sentences, no image | 10 of 12 |
| B | S + captions + black frames | 7 of 12 |
| X | S + real frames, neutral captions | 12 of 12 |
| F | S + captions + real frames (first round) | 12 of 12 |

Fisher exact, two-sided: X vs S p = 0.0046; X vs B p = 0.037; F vs B
p = 0.037; K vs S p = 0.089; B vs K p = 0.37.

- **The frames are read.** With captions that say nothing about returns or
  falls, the model still restores batch norm in 12 of 12, and every reason
  describes what the frames show ("both seeds fall over within about a
  second", "the best seed pitches forward into a crawl and the worst seed leans
  and topples"). Real frames beat black frames under identical text (12 against
  7 of 12, p = 0.037) and beat the score line alone (p = 0.0046).
- **The prediction for B was wrong.** Captions plus black frames restore less
  often (7) than the captions alone (10): unreadable images weaken the
  evidence instead of leaving the text to work.
- **Text can do it too.** Two sentences saying that the best and the worst
  seed fall (K) give 10 of 12; the curves as numbers gave 12 of 12.

What the two rounds show, for this one broken gene and without training the
edits: the repair needs evidence of *how* the gene fails, not just that its
score is low. Frames, a curve plot, a curve table or a sentence about falls
each supply it; the VLM does use the frames when it has them; and nothing here
needs the frames, because the curve table does as well. Raw answers:
`vlmloop_results/repair_edit/`.

### Repair test: parents and edit outcome (2026-11-21; children still training)

**Which faults break training** (score of the fault-injected parent, 10 seeds x
100k steps; base A 4,162, base B 3,997):

| fault | base A | base B |
|---|---|---|
| layer norm for batch norm | 566 | 354 |
| 16-unit critic | 649 | 349 |
| 8-unit actor | 1,199 | 1,233 |
| actor lr 1e-6 | 1,142 | 3,018 |
| critic lr 1e-2 | 1,354 | 2,738 |
| final lr 1e-2 | 1,990 | 1,266 |
| batch size 16 | 2,070 | 1,071 |
| critic lr 1e-6 | 2,588 | 1,837 |
| initial temperature 10 | 2,508 | 731 |
| batch norm off | 3,225 | 2,705 |
| tau 1 | 3,650 | 3,149 |
| policy delay 10 | 3,692 | 3,809 |
| weight norm off | 4,012 | 3,764 |
| actor lr 1e-2 | 4,023 | 3,943 |

14 of the 28 parents score below 2,250 (9 kinds of fault). Batch norm off
alone does not break the gene; layer norm in its place does, so the failure of
the matched runs' gene is better described as "layer norm for batch norm" than
as "batch norm off". The 10 parents of the test (`parents.tsv`): one per kind
of fault plus the second 16-unit critic.

**Edit outcome** (160 mutations: 10 parents x 4 draws x 4 arms; about 5.4 US
dollars; rule fixed above): the child moves the faulty setting back.

| arm | evidence | setting moved back |
|---|---|---|
| N | none | 7 of 40 (18%) |
| S | score + default's score | 25 of 40 (62%) |
| C | S + curves as numbers | 34 of 40 (85%) |
| V | S + plot + frames | 33 of 40 (82%) |

Paired within parent and draw (exact McNemar): V vs N 26 pairs to 0
(p < 0.0001); C vs N 27 to 0 (p < 0.0001); S vs N 18 to 0 (p < 0.0001);
V vs S 8 to 0 (p = 0.008); C vs S 9 to 0 (p = 0.004); V vs C 0 to 1 (p = 1).

- N moves the setting back in 7 draws; in 6 of the 40 draws the random focus
  names the faulty setting.
- The rule undercounts one parent. For initial temperature 10 (base 0.001)
  the C and V children all set 0.1 and say why ("returns stay near zero until
  about 50k steps ... an entropy bonus swamping the reward"); 0.1 is exactly
  the log-midpoint, which the rule does not count. Counting it: C 38, V 37 of
  40. The trained scores decide whether 0.1 repairs the gene.
- Final lr 1e-2 is fixed only when the focus is the learning rates (S, C, V:
  2 of 4 each); under the replay focus C and V read the late collapses as
  noisy updates and raise the batch size instead.
- Images against numbers: no difference on the edit (33 against 34).

47 distinct children are training (first 2 draws of every arm); the score
outcome follows.

### Repair test: score outcome (2026-11-21, all 47 children trained, none failed)

The first 2 draws of every arm, 10 broken parents: 20 trained children per
arm (10 seeds x 100k steps). `repairtest_analyze.py --final`; data in
`vlmloop_results/repair/`.

| arm | evidence | working (at least 3,000) | mean child | mean child - parent |
|---|---|---|---|---|
| N | none | 2 of 20 | 1,695 | +700 |
| S | score + default's score | 11 of 20 | 2,849 | +1,854 |
| C | S + curves as numbers | 15 of 20 | 3,299 | +2,304 |
| V | S + plot + frames | 15 of 20 | 3,233 | +2,238 |

The broken parent is the unit (mean of its 2 children per arm, n = 10; paired
t-test, with the exact sign-flip p beside it):

| contrast | mean difference [95% CI] | t(9) | p | sign-flip p | parents won / lost |
|---|---|---|---|---|---|
| V - N | +1,538 [+832, +2,244] | 4.93 | 0.0008 | 0.002 | 10 / 0 |
| C - N | +1,604 [+939, +2,268] | 5.46 | 0.0004 | 0.002 | 10 / 0 |
| S - N | +1,154 [+552, +1,755] | 4.34 | 0.002 | 0.004 | 9 / 1 |
| V - C | -66 [-456, +325] | -0.38 | 0.71 | 0.73 | 2 / 5 |
| V - S | +384 [-48, +816] | 2.01 | 0.075 | 0.086 | 8 / 1 |
| C - S | +450 [-222, +1,121] | 1.52 | 0.16 | 0.17 | 7 / 3 |

Pairs of children as the unit (20 per contrast): working walkers V 15 against
N 2 (McNemar p = 0.0002), C 15 against N 2 (p = 0.001), S 11 against N 2
(p = 0.004), V against C 15 and 15.

- **Evidence about the parent repairs broken genes**, across nine kinds of
  fault: every one of the 10 parents gains with C and with V, by about 1,500
  on average, and three quarters of the children walk against one in ten.
- **Pictures add nothing over the same curves as numbers**: -66, with a
  confidence interval of about 400 either side.
- **One line with the score gets most of it** (+1,154). The detailed evidence
  adds about 400 on top, which this test cannot separate from zero.
- **The predictions held**: N moves the setting back about as often as its
  focus names it; C and V do so in most draws and do not differ; S is between.
- The undercounted parent (initial temperature 10): the children that set 0.1
  score 2,398 (three of four), so that edit does not repair the gene within
  100k steps and the rule's verdict stands.
- Limits: faults made by hand, one setting each, on two base genes; Claude
  Opus 5.5 as the only model; 100k-step budget; 2 children per parent and arm.

## Replication of the matched runs (2026-11-21, written before generation 0 was trained)

The matched runs are one pair, and their gain came from one broken gene that
happened to be in the starting population. The repair test says the operator
works on other kinds of broken gene; this asks whether that carries into the
loop again, on new starting populations.

- **Starting population `vl_pop1`:** 10 genes drawn like `vl_pop0` from the
  team's 195 saved genes, new seed (20261121). Two of them, chosen by a second
  seeded generator, each get one fault of the kinds that broke training in the
  repair test (`make_pop0.py ... 2`; which ones is in `sample.json`). Two
  broken genes in ten is what `vl_pop0` had by chance. Whether they are in
  fact broken is measured in generation 0, like everything else.
- **Runs:** `vl_text_s1` and `vl_vlm_s1`, same settings as `vl_text_m1` and
  `vl_vlm_m1` (generation 0 + 8, 10 genes per generation, 10 seeds x 100k
  steps, mutation-only, evidence = plot + frames only for parents scoring
  below 2,250, reference `seedref`).
- **Read-out, as for the first pair** (`vlmloop_analyze.py`): share of
  evaluated offspring scoring at least 3,000; number below 1,500; mean elite
  and QD score of the final archive; top 5 retrained on fresh seeds.
- **Prediction:** the vlm run ends ahead on the share of working offspring and
  on the mean elite, by repairing the broken genes; the best gene is not
  expected to differ. If generation 0 holds no gene below 2,250, the two runs
  use the same operator and no difference is expected: the pair then counts
  as a null by construction and is reported as such.
- **More pairs:** further populations (seeds 20261122, 20261123) run one after
  the other. With the starting population as the unit, a paired test is
  reported only from 4 pairs up (the first pair included); below that, each
  pair is shown by itself.

### Replication, pair 2 (`vl_pop1`): result (2026-11-27)

Generation 0: 8 of 10 genes trained (two hit the 3.5 h limit, one of them the
gene given the temperature fault). The archive started with four cells, one of
them a failing gene (the batch-size-16 fault, 1,628). The relay on the local
machine stopped twice (2026-11-21 and 2026-11-23); generations without model
answers were set aside (`<run>/outage_20261121/`) and rerun, except the vlm
run's generation 8, which stayed empty. The runs are therefore compared at
generation 7, and the text run's own generation 8 is shown beside it.

| | text (gen 1-7) | vlm (gen 1-7) | text (gen 1-8) |
|---|---|---|---|
| offspring evaluated / trained | 55 / 55 | 51 / 51 | 65 / 65 |
| mean fitness | 2,902 | 3,795 | 2,898 |
| at least 3,000 | 24 (44%) | 42 (82%) | 30 (46%) |
| below 2,250 | 21 | 1 | 24 |
| below 1,500 | 5 | 0 | 8 |
| archive cells | 14 | 8 | 15 |
| cells whose elite is at least 3,000 | 5 | 6 | 5 |
| mean elite | 2,657 | 3,688 | 2,537 |
| QD score | 37,199 | 29,500 | 38,058 |
| best gene | 4,875 | 4,897 | 4,875 |

- **Offspring quality replicates**: 82% of the vlm run's children walk against
  44%, and one child falls below 2,250 against 21 (first pair: 85% against
  60%, 0 against 10 below 1,500).
- **The QD score does not**: the text run's failing children land in new cells
  and each adds to the sum (14 cells against 8). Counting cells with a walking
  elite, the runs are level (5 and 6). In the first pair the vlm run had the
  higher QD score with fewer cells; here it has the lower one. QD score on
  this archive rewards filling cells with walkers that fall.
- **Best gene tied again.**
- Not rerun on fresh seeds; the vlm run is one generation short.

Two pairs, same direction on offspring quality and mean elite, opposite on QD
score. A paired test across starting populations still needs more pairs.
