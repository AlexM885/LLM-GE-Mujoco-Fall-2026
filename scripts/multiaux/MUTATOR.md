# Mutator pilot: does a frontier VLM that sees the parent write better children?

Follows the coach pilot (`COACH.md`, not passed: reward weights are too weak a
lever). Here the lever is the one LLM-GE already evolves: the gene's XQC
settings (`get_architecture_kwargs`, `get_xqc_kwargs`). Written before any
mutator output existed.

## Design

- **Parents (4):** G1 the seed gene (XQC defaults); G2, G3, G4 the genes at the
  5th, 30th and 70th percentile of the step-300k return among the 195 saved
  Walker2d genes with a capture (`xqc-baseline/runs/llmge`: xXxcjWDt..., xXxzlzmK...,
  xXxEejU0...).
- **Mutator:** Claude Opus 5.5, one child per parent per call, two independent
  calls per arm (8 children per arm). It may edit any settings within the
  gene's legal ranges.
- **Arms (what the mutator sees of the parent):**
  code = settings only (what today's mutation prompt shows);
  curve = + one training run's evaluation curve to 300k steps;
  tele = + curve + telemetry table of the 16 clip moments;
  clip = + curve + the 16 frames (steps 400-520, legs recoloured).
- **Evaluation:** every child and parent trains from scratch with
  `train_arm.sbatch` (no shaping), 300k steps, seeds 10..19; score = mean final
  evaluation return over the 10 seeds. Effect of a mutation = child - parent
  (seed-paired). G1's parent run is `stage2b/control/seed10`.

## Fixed analysis

Per arm: mean effect over its 8 children, share of children above their parent.
Contrasts clip - code, clip - curve, clip - tele on the mean effect, tested by
permuting arm labels among the children of the same parent (exact or 100k
draws). Also reported: the same on the area under the evaluation curve.

## Decision

Build the in-loop VLM mutator if the clip arm's children beat their parents on
average and the clip arm is not below the code arm. Vision gets the credit only
if clip beats tele; a curve-vs-code gap means the learning curve, not the
picture, is what the mutation prompt lacks.

## Limits known in advance

Today's mutator (llama3.3) is not an arm, so this does not measure "frontier
model vs incumbent". The parent's feedback comes from one 500k-step seed (G1:
seed 10 of the control), not from the 10-seed evaluation runs. 8 children per
arm detects only large differences.

## Result (2026-11-12, 31 of 32 children; code_G2_d1 still training)

Analysed with `scripts/multiaux/mutator_analyze.py`. 20 distinct children among
the 32 (identical edits are trained once and counted for each arm that wrote them).

Parents over 10 seeds at 300k steps: G1 5658 (sd 638), G2 3638 (sd 2261),
G3 5137 (sd 1712), G4 5609 (sd 320). G2 and G3 were picked from one saved seed
(1023 and 3854): much of their "weakness" was seed luck.

| arm | children | mean effect on final return | above parent | G1 | G2 | G3 | G4 |
|---|---|---|---|---|---|---|---|
| code | 7 | -5 | 3/7 | -349 | +558 | -36 | +88 |
| curve | 8 | +507 | 4/8 | -509 | +2240 | +591 | -292 |
| tele | 8 | +319 | 4/8 | -509 | +1636 | +591 | -442 |
| clip | 8 | +356 | 4/8 | -469 | +1690 | +591 | -388 |

Contrasts on the mean effect (permutation within parent): clip - code +361
(p 0.19), clip - curve -151 (p 0.17), clip - tele +37 (p 0.55), curve - code
+513 (p 0.13). Same picture on AUC (clip - tele +14, p 0.89).

- **Decision rule:** the clip arm's children beat their parents on average and
  are not below the code arm, so the rule's first clause is met; the vision
  clause is not (clip = tele, and curve alone is at least as good).
- **What the feedback does:** all the gain is G2 (wide 1280/640 nets, high seed
  variance). Every arm that saw its flat learning curve shrank the network and
  raised the initial temperature: +1.4k to +2.2k. The code-only arm could not
  know and added batch size or updates.
- **What it costs:** on the two parents that already work (G1, G4) the informed
  arms' "stabilising" edits (batch 512, lower lr_end) lost 300-500; code-only
  lost less.
- **Vision:** on G1, G3 and G2 the curve, telemetry and clip arms wrote the same
  or nearly the same child. The clip adds a gait description to the reason, not
  a different edit.
- **Limits:** 4 parents, one of which carries the effect; no contrast reaches
  p < 0.1; the incumbent llama3.3 mutator is not an arm.

code_G2_d1 (c_G2_0dcc26d9: 1280-wide nets, batch 512, 3 updates per step) trains at
about 15-25k steps per hour and will run out of resubmits near 230k steps; the
table is reported without it.
