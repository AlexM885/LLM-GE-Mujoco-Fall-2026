# Archive axis discovery: protocol

Offline and exploratory: it reads saved rollouts of already trained genes and
neither trains a policy nor changes a running experiment. The last section,
"Evolution runs", is the follow-up that does train: the loop run on the axes
chosen here.

## Purpose

The MAP-Elites archive of the Walker2d-v5 runs is indexed by `foot_contact_0`
and `foot_contact_1` (share of steps the right / left foot touches the ground).
Both correlate about -0.93 with return, so the archive mostly sorts policies by
how good they are rather than by how they move. The question: can a model that
watches the policies propose better behaviour axes, and does watching (the
clips) matter, or would the same model do as well from numbers?

Each proposer writes axes as small Python functions `measure(ep) -> float` over
one recorded episode. `src/axis_discovery.py` screens them on the saved policies
with rules fixed in advance, builds the archive each arm's two best axes would
induce, and compares the archives with a yardstick no arm optimises. Its module
docstring is the exact specification; this note is the protocol.

## Arms

| arm | what the proposer gets | why it is there |
| --- | --- | --- |
| `baseline` | nothing: `foot_contact_0` x `foot_contact_1`, built in | the archive in use today |
| `vlm` | clips of the gene sets (frames in time order) | the hypothesis |
| `text` | the telemetry digest of the same frames, no images | the same model without sight: are the clips needed? |
| `blank` | the `vlm` prompt with black frames of the same number and size | placebo: what the model proposes from the prompt alone |
| `random` | no proposer: random linear combinations of per-episode state statistics, written in the same file format | the floor: what the screen lets through by chance |

Every arm except `baseline` is one file `<root>/axes/proposals/<arm>.json`:

```json
{"arm": "vlm", "axes": [{"name": "...", "description": "...", "code": "def measure(ep):\n    ..."}]}
```

All arms see the same gene sets, the same instructions and the same output
format, and propose the same number of axes. `ep` is a dict of numpy arrays for
one episode (`obs`, `action`, `step`, `x_position`, `x_velocity`, `reward*`,
`torso_z`, `pitch`, `terminated`, `foot_contact`, and `dt`); the code may use
`np`, `math` and a few builtins only (no imports, no file access). No proposer
is shown returns, the panel below, or another arm's proposals.

## Rules fixed in advance

Constants in `src/axis_discovery.py`. They were set before any proposal was
read and are not tuned afterwards.

- Only episodes of at least 200 steps count. A gene with none is a non-walker
  and is left out everywhere (the count is reported).
- An axis is accepted when, over the valid genes:
  - it has a value for at least 90% of them (a measure that raises or returns
    NaN/inf on any counted episode of a gene has no value for that gene);
  - |Spearman correlation with return| is at most 0.7;
  - it occupies at least 6 of 10 equal-width bins between its 2nd and 98th
    percentile;
  - stability is at least 0.7: the Spearman correlation between the axis
    computed on one episode and on another episode of the same gene;
  - redundancy is at most 0.8: the largest |Spearman| with `foot_contact_0`,
    `foot_contact_1` and the axes already accepted in the same arm.
- Within an arm the axes are taken in descending
  score = entropy x stability x (1 - |correlation with return|) and accepted
  greedily. The arm's archive uses its first two accepted axes. An arm with
  fewer than two has no archive, and that is its result.
- Archives are 10 x 10, equal-width bins between the 2nd and 98th percentile of
  each axis, one elite (highest return) per cell.

## The neutral yardstick

An arm's own axes cannot judge its archive: any two axes fill their own grid.
The comparison therefore uses a held-out panel of twelve plain gait measures
(torso pitch mean and spread, stride frequency, duty-factor asymmetry, flight
and double-support fractions, torso height, knee and hip range, control energy
per metre, hip anti-phase, forward speed). The panel was fixed before any
proposal existed, is never shown to a proposer, and plays no part in choosing
the gene sets.

On each arm's elites, in the z-scored panel space, the report gives the mean
pairwise distance, the Vendi score (the effective number of distinct
behaviours) and the panel coverage (share of each feature's range the elites
reach). All three grow with the number of elites, and arms fill different
numbers of cells, so every number is shown next to two references of the same
size K: the K genes of highest return, and 2000 random K-subsets of the valid
genes (seeded). An arm whose value lies inside the random subsets' 2.5-97.5
interval has not found more diverse policies than drawing K genes at random.

The report also lists pairs of axes from different arms with |Spearman| above
0.9: two arms that found the same axis under different names.

What would count as support for the clips: the `vlm` arm gets an archive, its
yardstick numbers lie above the random interval and above `baseline`, and the
`text`, `blank` and `random` arms do not match it. If `text` matches `vlm`, the
frames were not needed; if `blank` or `random` match it, the proposer's
knowledge of walking (or chance) was enough.

## Commands, in order

`$ROOT` is `$MULTIAUX_ROOT`; everything of this experiment lives in `$ROOT/axes`.

1. Select the genes (login node, any Python 3.8+). `N` is the number of genes
   to screen on, spread evenly over the return distribution; every rank
   correlation and the 100-cell archives are computed over these genes, so
   take as many as there are distinct trained genes to spare:

   ```bash
   python3 scripts/multiaux/select_probe_genes.py --n $N --out-dir $ROOT/axes
   ```

2. Capture them with three episodes each (GPU node; frames are written for
   episode 0 only, the states for all three; the stability rule needs at least
   two episodes per gene):

   ```bash
   PARENTS_FILE=$ROOT/axes/genes.txt CAPTURE_ROOT=$ROOT/axes/captures EPISODES=3 \
       MIN_TOP=0 MIN_BOTTOM=0 sbatch --export=ALL scripts/multiaux/capture.sbatch
   ```

3. Choose the gene sets both proposers are shown (walkers with return >= 1000,
   by return tercile, 4 sets of 4 genes per tercile, seed 0):

   ```bash
   python src/axis_discovery.py sets --captures $ROOT/axes/captures --out $ROOT/axes
   ```

4. Write the telemetry digests for the `text` arm, one per set
   (`digest_key.json` maps "Policy A", ... back to gene ids):

   ```bash
   python src/axis_discovery.py digest --captures $ROOT/axes/captures \
       --sets $ROOT/axes/sets.json --out $ROOT/axes/digests
   ```

   A digest has one row per frame of the clip (the steps recorded in the
   capture's `manifest.json`): torso height, torso pitch, the six joint angles,
   forward velocity, which feet are on the ground. No return and no statistic
   over the episode, because the clip shows neither.

5. Collect the proposals: run each proposer on every set (`vlm`: the clips of
   the set's genes from `captures/<gene>/frames`; `text`: `digests/<set>.txt`;
   `blank`: black frames) and write its axes, plus the `random` arm's, to
   `$ROOT/axes/proposals/<arm>.json`.

6. Screen and compare:

   ```bash
   python src/axis_discovery.py report --captures $ROOT/axes/captures \
       --axes $ROOT/axes/proposals/*.json --out $ROOT/axes/report
   ```

   This writes `report.json` and `report.md`. `--panel-arm` adds the panel's own
   features as an arm: an upper reference only, since the yardstick is not
   neutral for it.

Steps 3, 4 and 6 need numpy only and run in seconds on the login node.

## Reading the result

- The screen and the yardstick are computed on the same captured genes, and
  the genes shown to the proposers are among them. The numbers describe this
  population; they are not a held-out test.
- The percentiles are descriptive and unadjusted for the number of arms.
- A higher QD score is not evidence for an arm: an axis pair that spreads genes
  over more cells collects more elites whatever the axes mean. Read it with the
  cells filled and against the yardstick.
- An offline archive only re-sorts existing policies. Whether a new axis pair
  helps evolution find better or more varied policies needs a run that uses it.

## Evolution runs

The offline screen chose two pairs of axes (`axes_selected.json`: name,
provenance, code and the grid range of each axis, the 2nd..98th percentile over
the saved genes). These runs test them in the loop: the plain LLM-GE evolution
on Walker2d-v5 with XQC genes, once per archive.

| arm | archive axes |
| --- | --- |
| `baseline` | `foot_contact_0` x `foot_contact_1`, each over [0, 1] |
| `vlm` | `stance_knee_crouch` x `touchdown_foot_placement` |
| `text` | `vertical_bounce` x `torso_pitch_oscillation` |

The arms differ in one setting, `LLMGE_MAP_DESCRIPTORS` (which two results
columns index the archive, and their ranges). Identical in every arm: the seed
gene (`sota/XQC/llmge/network.py`), prompts, operators and LLM, no reward
shaping of any kind, a 10 x 10 grid, 10 genes per generation, generation 0
plus 30 more (310 genes), 100,000 training steps x 3 seeds per gene, 10
evaluation episodes per seed, parents drawn uniformly from the archive
(`USE_LLM_EMITTERS=0`: with the emitters on, the prompts would name the axes
and the arms would differ in more than the archive). Fitness is the plain
return everywhere. The controller's random choices are not seeded, so one run
per arm is one sample; repeat an arm under a new run name for more.

Every gene of every arm logs all measures in its results CSV, by column name:
`foot_contact_0/1`, the four axes above and the twelve panel measures as
`panel_<name>` (`sota/XQC/behavior_axes.py`: the axis code is the JSON's, the
panel is `axis_discovery.PANEL`). They are computed on the gene's evaluation
rollouts and averaged over all seeds and episodes, like foot contact. Unlike
the offline screen, short episodes are not left out, so that every trained
gene has a value on every arm's axes; a value outside an axis range falls in
the edge bin. A measure that cannot be computed is `nan`, and such a gene
stays out of an archive that uses that axis.

Launch (login node, from the checkout the jobs run, `$MULTIAUX_REPO`). The arms
can share one LLM server chain; each run needs its own controllers:

```bash
scripts/multiaux/launch_axes_run.sh baseline axes_baseline_r1 6 3
# its output prints "servers: <ids>"; start the others after the first of them
LLMGE_AFTER_SERVER=<first server job id> scripts/multiaux/launch_axes_run.sh vlm  axes_vlm_r1  0 3
LLMGE_AFTER_SERVER=<first server job id> scripts/multiaux/launch_axes_run.sh text axes_text_r1 0 3
```

Arguments: arm, run name, LLM-server jobs (8 h, 2 GPUs each, chained),
controller jobs (ice-cpu, 18 h each, chained; each resumes from the newest
checkpoint), optional controller time. The controller submits one CPU job per
LLM edit and one 1-GPU job per gene. Settings are exported variables (see the
script header); they are written to `<run>/axes_run.env`, and a relaunch of the
same run name with other settings is refused. `DRY_RUN=1` prints them and
submits nothing. A run that needs more controller or server jobs is relaunched
with the same command once its recorded jobs have left the queue.

Where things land, all under `$MULTIAUX_REPO`: `<run>/axes_run.env`,
`<run>/chain_jobs.txt`; `<run>/island_llama3_Mujoco-XQC/` with
`checkpoint_gen_<g>.pkl` (they record the grid: a resume with other axes or
bins is refused), `archive_log.csv` (one row per generation) and
`gene_log.csv` (one row per evaluated gene); `<run>/global_data/`;
`sota/XQC/llmge/results/<gene_id>_results.csv` and `models/network_<gene_id>.py`
for the genes of all runs (ids are unique); each gene's XQC run directory with
`descriptors.json` and `actor.pkl` under `$XQC_RUNS/llmge/<gene_id>/`.

Monitor:

```bash
scripts/multiaux/axes_status.sh [RUN_NAME...]
```

Per run and finished generation: genes evaluated, genes that trained, cells
filled on the run's own axes, QD score (sum of the cells' best return), best
return, and the run's jobs still in the queue.

Compare (finished or running runs; numpy only, no captures needed):

```bash
python src/axis_discovery.py runs \
    --run baseline=$MULTIAUX_REPO/axes_baseline_r1 --run vlm=$MULTIAUX_REPO/axes_vlm_r1 \
    --run text=$MULTIAUX_REPO/axes_text_r1 --out $ROOT/axes/runs [--first N]
```

writes `runs.json` and `runs.md`: per run, cells filled and QD on its own axes
and on every other arm's axes (all its trained genes re-binned on that pair's
ranges), and the yardstick on the `panel_` columns for each of those elite
sets against the top-K-by-return and random-K subsets of the same run's
genes. The panel is z-scored over the genes of all compared runs together, so
the numbers of different runs are on one scale. `--first N` uses each run's
first N trained genes, to compare runs of unequal progress.

Reading it: a run fills its own grid because it selects on it, so its own row
says little. The comparison is on the axes a run did not optimise, on the
yardstick, and on best return (an archive that keeps more varied parents is
only useful if it does not cost return).
