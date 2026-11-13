# Aux-reward optimisation: which terms, how strong, which mode?

Goal: find the reward-term weights that most improve XQC on Walker2d-v5, then
confirm them on fresh seeds. Written before any screen run.

## What the existing runs already say

100 shaped walkers with 100 weight mixes (coach pilot + equal arm, PBRS, total
30, seeds 10..29) against their 20 unshaped controls, regression with seed
fixed effects:

| per unit of weight | upright | height_margin | forward_speed | leg_alternation | steady_pitch |
|---|---|---|---|---|---|
| final return | +37 (t 1.1) | +23 (0.5) | -82 (-1.7) | -75 (-1.9) | +24 (0.7) |
| mean return over training | +13 (1.0) | +12 (0.6) | +2 (0.1) | **-60 (-3.7)** | -17 (-1.3) |
| return at 100k | +7 (0.2) | +52 (1.0) | +50 (1.0) | **-124 (-2.9)** | -64 (-1.8) |

Shaping at total 30 slowed learning on average (mean return over training -301,
se 129). leg_alternation is the term that does it: a product of two joint
velocities, so its potential jumps every step.

## Screen

- Library `hand_walker2d_v2.json`: the five terms plus `speed_high` (speed up to
  8 m/s; forward_speed saturates at 4, below where trained walkers run) and
  `stride_open` (thigh separation, a position-based stride term).
- 160 runs: 16 jobs x 10 seeds, each seed its own weight vector
  (`auxopt_design.py`, seeded; `auxopt_design.json`). Each term is switched on
  with probability 0.45 (steady_pitch 0.3, leg_alternation 0.2), weight
  log-uniform in [3, 100] for PBRS and [0.1, 3] for bonus mode. 8 jobs per mode,
  outer seeds 10 and 20, 300k steps. Controls: `stage2b/control/seed{10,20}`.
- Outcomes per run: final return, mean return over training (AUC), return at 100k.
- Model per mode: outcome ~ seed fixed effects + for each term (on/off) and
  (log weight when on). Reported with standard errors.

## Confirmation

The screen picks one weight vector per mode (terms with a positive on-effect on
AUC and final return, at the weight level the fit prefers; none if no term is
positive). Each pick and an unshaped control train on 20 fresh seeds (30..49),
all seeds with the same weights. Pass = paired difference vs control > 0 with
the 95% CI excluding 0, on AUC or final return, without losing the other.

## Screen result (2026-11-13)

160 shaped runs (80 per mode) against the 20 unshaped controls of
`stage2b/control`, analysed with `auxopt_analyze.py`. `on` = effect of switching
the term on at the mode's geometric-mean weight (PBRS 19, bonus 0.55), `slope` =
change per e-fold more weight; t in brackets.

Shaped minus control, mean over all runs (se): PBRS AUC -397 (94), final -332
(203), 29/80 beat their control seed on AUC. Bonus AUC -154 (76), final -213
(146), 30/80. A random draw from this library hurts in both modes.

| term | PBRS AUC on / slope | PBRS final on / slope | bonus AUC on / slope | bonus final on / slope |
|---|---|---|---|---|
| upright | -229 (-1.8) / -171 (-1.8) | -327 (-1.1) / -282 (-1.3) | -123 (-0.9) / -61 (-0.5) | -54 (-0.2) / -57 (-0.2) |
| height_margin | +46 (0.4) / +105 (1.0) | -168 (-0.6) / +293 (1.2) | -214 (-1.6) / -242 (-2.0) | -238 (-0.8) / -70 (-0.3) |
| forward_speed | +2 (0.0) / -35 (-0.3) | -250 (-0.8) / -312 (-1.0) | +17 (0.1) / +206 (2.1) | -159 (-0.6) / +179 (0.9) |
| leg_alternation | -871 (-4.6) / -607 (-3.1) | -1137 (-2.5) / -634 (-1.4) | -48 (-0.2) / -100 (-0.6) | +219 (0.5) / -112 (-0.3) |
| steady_pitch | -190 (-1.4) / -119 (-0.9) | -198 (-0.6) / -93 (-0.3) | -31 (-0.2) / -74 (-0.6) | +231 (0.7) / -20 (-0.1) |
| speed_high | +258 (1.7) / -7 (-0.1) | +712 (2.0) / +207 (0.8) | -1 (0.0) / +125 (1.0) | -175 (-0.6) / -72 (-0.3) |
| stride_open | -224 (-1.6) / +118 (1.0) | -285 (-0.8) / -48 (-0.2) | +64 (0.5) / -55 (-0.7) | -57 (-0.2) / -337 (-2.0) |

- `leg_alternation` under PBRS is the one clear effect in the screen, and it is
  harmful, more so with more weight (same sign as the regression on old runs).
- `speed_high` under PBRS is the only term positive on both AUC and final return.
- No bonus term is positive on both outcomes at the centre weight. None of the
  28 on-effects would survive a multiplicity correction except leg_alternation.

### Confirmation picks (stage `auxconf`, outer seeds 30 and 40)

| arm | mode | weights | status |
|---|---|---|---|
| control | none | - | the comparison |
| pbrs_speedhigh50 | pbrs | speed_high = 50 | the pick by the rule above; 50 is about one e-fold over the centre, where the final-return slope points and the AUC slope is flat |
| bonus_fwd3 | bonus | forward_speed = 3 | exploratory. By the strict rule the bonus pick is "none". forward_speed is the only bonus term whose slope is positive on both outcomes, so at the top of the range the fit predicts AUC about +370 and final about +150; this is an extrapolation to the edge of the tested range |

Pass criterion unchanged: paired difference vs control over the 20 seeds > 0
with the 95% CI excluding 0 on AUC or final return, without losing the other.

## Confirmation result (2026-11-13): not passed

20 fresh seeds (30..49), 300k steps, paired with the unshaped control
(`auxconf/control`: final 4625, AUC 4095, return at 100k 3332). Mean paired
difference [95% CI], dz, sign-flip p, seeds won.

| arm | final return | AUC | return at 100k |
|---|---|---|---|
| pbrs_speedhigh50 | -282 [-1563, +999], dz -0.10, p 0.65, 10/20 | -141 [-416, +134], dz -0.24, p 0.29, 7/20 | +432 [-600, +1464], dz 0.20, p 0.39, 10/20 |
| bonus_fwd3 (exploratory) | +435 [-911, +1782], dz 0.15, p 0.50, 12/20 | -168 [-548, +212], dz -0.21, p 0.36, 10/20 | +446 [-434, +1326], dz 0.24, p 0.30, 13/20 |

- Neither arm beats the control. The screen's `speed_high` effect (+258 AUC,
  +712 final) did not replicate: it was the best of 14 term-by-mode estimates,
  none of which was individually significant after correction.
- What the data supports for this library on Walker2d with XQC: the best weight
  vector is no shaping. The only reliable effect in 280 shaped runs (100 old,
  160 screen, 20+20 confirmation) is that `leg_alternation` under PBRS slows
  learning; it should be dropped from any library a VLM or evolution draws from.
- Resolution: with 20 paired seeds the CI half-width is about 300 on AUC and
  1300 on final return, so a gain smaller than that is not excluded.
