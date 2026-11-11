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
