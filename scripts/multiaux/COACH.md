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

## Result (2026-11-11): not passed

120 walkers (6 arms x 20 seeds), 3 unshaped episodes each, analysed with
`scripts/multiaux/coach_analyze.py` (raw output: PACE
`$MULTIAUX_ROOT/coach/captures`, 8 training runs under `coach/<arm>/seed{10,20}`).

| arm | gait index | return | lean | alternation | asymmetry | irregularity | transport | roughness |
|---|---|---|---|---|---|---|---|---|
| none (parents) | -0.03 | 5217 | 0.295 | 0.765 | 0.488 | 0.164 | 2.10 | 0.295 |
| equal | -0.07 | 5130 | 0.269 | 0.715 | 0.445 | 0.113 | 2.33 | 0.260 |
| random | -0.03 | 5082 | 0.263 | 0.710 | 0.384 | 0.128 | 2.27 | 0.254 |
| blank | -0.28 | 4697 | 0.192 | 0.716 | 0.576 | 0.237 | 2.46 | 0.271 |
| text | -0.03 | 5167 | 0.250 | 0.740 | 0.534 | 0.148 | 2.36 | 0.276 |
| vlm | -0.12 | 5383 | 0.315 | 0.788 | 0.337 | 0.150 | 2.46 | 0.275 |

Fixed contrasts, paired over 20 seeds (mean [95% CI], dz, sign-flip p):

| contrast | index | return |
|---|---|---|
| vlm - random | -0.09 [-0.61, +0.42], dz -0.09, p 0.66 | +301 [-801, +1403], dz 0.13, p 0.58 |
| vlm - equal | -0.06 [-0.62, +0.51], dz -0.05, p 0.82 | +253 [-788, +1293], dz 0.11, p 0.62 |
| vlm - text | -0.10 [-0.50, +0.31], dz -0.11, p 0.65 | +216 [-768, +1199], dz 0.10, p 0.66 |
| vlm - blank | +0.16 [-0.39, +0.70], dz 0.14, p 0.56 | +685 [-478, +1849], dz 0.28, p 0.23 |

- **Decision:** vlm does not beat random or equal on the index, so the in-loop
  coach run is not built.
- **No arm moved the index or return against the parents** (random - none index
  0.00, return -135; equal - none index -0.04, return -87). Per-walker weights
  over this library at total weight 30 are too weak a lever for a coach to matter.
- **Components (uncorrected, 8 metrics x 4 contrasts):** vlm children are more
  symmetric than text (-0.19, p 0.046) and blank (-0.27, p 0.002) children and
  more regular than blank (p 0.02), but lean more than blank (p 0.03) and spend
  more transport cost than the parents (+0.36, p 0.01). None survives correction
  except vlm-vs-blank asymmetry.
- **Caveats:** one walker in each of equal, random, blank and vlm had no
  qualifying episode (counted as -3 on every component); the coach is one
  model, one prompt, one draw.
