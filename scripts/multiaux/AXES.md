# Archive axis discovery: protocol

Offline and exploratory. Nothing here trains a policy or changes a running
experiment; it reads saved rollouts of already trained genes.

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
