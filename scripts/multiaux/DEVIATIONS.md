# Deviations from the pre-registered protocol

Every change to a decision rule in README.md made after seeing data is listed
here, with the data it was made on and who approved it.

## 1. Stage 2b shaping strength: TOTAL = 30 instead of the sweep argmax (TOTAL = 1)

- **Rule (README):** Stage 2b uses the Stage 2a TOTAL with the highest mean paired
  AUC difference vs control.
- **Stage 2a result (outer seed 0, 10 seed pairs, 300k steps, hand library):** no
  strength differed from control. AUC diff [95% CI]: TOTAL 1: +203 [-367, 904];
  3: -81 [-526, 418]; 10: -16 [-553, 519]; 30: +113 [-503, 762]. |dz| <= 0.18,
  all sign-flip p >= 0.67. The rule therefore picked TOTAL = 1 from noise.
- **Problem:** at TOTAL = 1 the shaping is ~2% of the per-step base reward
  (aux_audit ratio 0.019), so Stage 2b would compare the libraries at a strength
  where they barely act on training; a null there would mostly mean "too weak".
- **Change:** Stage 2b uses TOTAL = 30, the strongest strength that did not hurt
  (ratio ~0.59 of base reward; final-return wins 7/10; AUC dz +0.11). This picks
  the arm that maximises the libraries' leverage, not the best-scoring arm
  (TOTAL = 1 scored higher), so it does not bias Stage 2b toward a positive result.
- **Approved by:** Neel Sani, 2026-11-07, before any Stage 2b library arm ran.
  Only the Stage 2b control runs (seeds 10 and 20, which do not depend on TOTAL)
  had been submitted.
