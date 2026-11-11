# Coach pilot: does a VLM pick the right reward knobs for a walker?

One mutation step, tested before any in-loop run is built. Written before any
coach output existed; the index (`src/gait_index.py`) and the contrasts below
are fixed.

## Question

A gene can carry weights over the hand-written shaping library
(`sota/XQC/aux_libraries/hand_walker2d.json`: upright, height_margin,
forward_speed, leg_alternation, steady_pitch; potential-based, training only).
Given a parent walker trained without shaping, does a coach that looks at the
parent choose weights whose child walks better than a child with random weights,
with equal weights, or with weights chosen from a telemetry table?

## Parents and pairing

The 20 walkers of the Stage 2b unshaped control (`stage2b/control/seed10` and
`seed20`, inner seeds 0..9, default XQC, 300k steps). Every arm retrains the
same 20 seeds with `train_arm.sbatch` (NUM_SEEDS=10, MAX_STEPS=300000, PBRS,
total weight 30), giving seed-paired children. `WEIGHTS` is a JSON list of 10
weight objects, one per inner seed, so each parent's child gets its own weights.

## Arms

| arm | weights for seed i |
|---|---|
| none | no shaping: the parent itself (`stage2b/control`, already trained) |
| equal | 6 on every term (`stage2b/hand`, already trained) |
| random | 30 x a Dirichlet(1,1,1,1,1) draw, seeded |
| vlm | the coach sees the parent's clip (16 frames, steps 400-520) |
| text | the same model reads the telemetry digest of the same frames |
| blank | the same model sees black frames |

The coach (Claude Opus 5.5) gets the five terms with their descriptions and must
return non-negative weights summing to 30 plus a one-line diagnosis. It never
sees returns, the index, or other arms.

## Outcome

Each child and parent is rolled out for 3 episodes (`coach_capture.sbatch`) and
scored with `src/gait_index.py` (lean, alternation, asymmetry, irregularity,
transport, roughness; composite = mean z-score over all walkers of the
analysis). Per arm and seed: index(child) - index(parent), and the same for
return.

Fixed contrasts on the paired differences over the 20 seeds (mean, 95% CI,
dz, sign-flip permutation p): vlm vs random, vlm vs equal, vlm vs text, vlm vs
blank; each for the index and for return. The components are reported
separately. Circularity note: lean and alternation are close to two library
terms, so the index is partly what the knobs reward; the test is whether
per-walker choices beat random and equal choices at the same total weight, not
whether shaping moves the index.

## Decision

Build the in-loop run only if vlm beats random and equal on the index without
losing return. vlm vs text decides whether vision gets the credit.

## Commands

```bash
# parents (and later children): clips + states
RUNS_FILE=$MULTIAUX_ROOT/coach/parents.txt CAPTURE_ROOT=$MULTIAUX_ROOT/coach/captures \
    sbatch --export=ALL scripts/multiaux/coach_capture.sbatch
# one arm, one outer seed
source scripts/multiaux/common.sh
NUM_SEEDS=10 MAX_STEPS=300000 EVAL_INTERVAL=25000 \
    ma_submit_arm coach vlm 10 sota/XQC/aux_libraries/hand_walker2d.json "$(cat weights_vlm_seed10.json)"
```
