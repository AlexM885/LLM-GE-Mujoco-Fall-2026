# Multi-aux experiment: results

Branch `neel/multi-aux-reward`. Protocol and pre-registered rules: `README.md`.
The one post-hoc rule change is in `DEVIATIONS.md`. Raw outputs live on PACE
under `/storage/ice1/5/8/nsani3/multiaux/` (each stage has `report.md` and
`report.json`). Everything below is Walker2d-v5 with XQC (paper defaults) and
300k training steps per seed. Paired comparisons use common random numbers:
arms share outer seed and inner seed. Shaping is PBRS with Phi(terminal) = 0
and the learner's gamma, applied to the training reward only. Evaluation is
always the plain environment return.

## The question

The team doc's idea was that a VLM writes several bounded reward components and
evolution picks their weights. Two things were tested:

1. Does a VLM-written component library help XQC learn?
2. Does the VLM need to *see* the robot? This is the user's flaw test: in MuJoCo
   every frame is a function of the state, so text or telemetry might do as well.

## Stage 1: does seeing change what Gemma-3-27B writes?

Gemma-3-27B saw labelled 16-frame clips (steps 400-520, every 8 steps, legs
recoloured) of 2 top parents (returns about 7.2k and 7.1k) and 2 bottom parents
(about 0.7k). It wrote 5-component libraries, 8 samples per mode.

| mode | usable libraries | components scoring top parents above bottom ones |
|---|---|---|
| visual (real frames) | 8/8 | 53% |
| blank (black frames) | 8/8 | 44% |
| shuffled frames | 8/8 | 55% |
| text only | 6/8 | 46% |

- **What the components read:** visual differs from text (permutation p = 0.0002)
  but not from blank (p = 0.21). Every image mode writes posture components
  (torso height, pitch, knees) and text writes velocity components. Having images
  in the prompt causes the difference, not what the images show.
- **Accuracy:** components point the right way about half the time in every mode.
  Mode differences have p >= 0.30.
- **Copying:** none of the libraries copied the hand library or the retracted
  `tanh(v/4)` prompt example. The prompt scrub worked.

## Video-native model (user's hypothesis: Gemma has no temporal encoding)

LLaVA-NeXT-Video-7B-32K (Mistral-7B backbone, CLIP vision, frame order encoded)
ran the same ablation. Each parent's clip was one ordered video.

- **Library writing:** 0 of 32 libraries were usable, and the same happened with
  black videos. The model writes bare expressions (`np.abs(info[8]) > np.abs(info[8])`)
  or broken syntax. It cannot do the coding task.
- **Plumbing note:** the model's own chat template silently drops video items, so
  the prompt would have contained zero video tokens. The emitter uses its own
  template and checks the video token count and tensor shape on every request.

## Perception probe: can the models see motion at all?

24 trained walkers span returns of about 150-6900. Each clip has 16 frames, with
no telemetry. Multiple-choice answers are checked against the recorded states for
exactly the frames shown. Conditions are real order, the same frames shuffled, and
black frames.

| accuracy | Gemma-27B real | shuffled | blank | LLaVA-Video real | shuffled | blank | Perception-LM real | shuffled | blank | majority guess |
|---|---|---|---|---|---|---|---|---|---|---|
| motion (leg alternation, speed) | 47% | 47% | 42% | 65% | 65% | 70% | 44% | 44% | 42% | 86% |
| static (flight, lean) | 38% | 38% | 35% | 8% | 8% | 8% | 21% | 21% | 21% | 71% |

- **Real vs shuffled:** no difference on any question for either model (exact
  McNemar p = 1.0 throughout). Real vs blank differs by at most a few answers.
- **Video model answers by prior:** it says "alternate", "no flight phase", "no
  fall" and "leaning forward" for every clip, whatever it is shown. Of the 24
  clips, 22 have a flight phase and 12 lean backward.
- **Gemma and speed:** Gemma never answers "fast" (21/24 clips are fast). The
  camera tracks the robot, so speed only shows as floor motion.
- **Perception-LM-8B** (Meta, video-native, PE vision encoder, trained on
  fine-grained video QA; run 2026-11-08 once access was granted) fails the same
  way. Real vs shuffled: no difference on any question (McNemar p = 1.0). It says
  "alternate" for every clip, "no flight phase" for 23/24, "no fall" for all, and
  "upright" for 19/24 (12 lean backward). The frames do reach it: on speed it
  answers "moderate"/"slow" for real clips but "slow" for every black clip. It
  never answers "fast". It ran in its own chat format (video first, then the same
  text), checked against the released template, 256 video tokens per frame, all 16
  frames kept. Combined report: `probe/report_all/`.
- **Pitch sign (verified):** +rooty leans forward. The top walkers (pitch about
  -0.66) lean backward while running.

So the allowed open VLMs extract neither motion nor static posture from these
renders: an image model (Gemma-3-27B), a video model (LLaVA-NeXT-Video-7B) and a
video model built for fine-grained perception (Perception-LM-8B). Temporal
encoding alone does not fix that.

**Frontier check: the renders are readable.** The same probe (same 24 clips,
questions, option order and frames; real and shuffled) was answered blind by
Claude subagents acting as an image VLM: 8 agents, 6 clips each, frames renamed
f01-f16 in shown order, no telemetry, no agent saw the same clip in both
conditions. Scored with `analyze_probe.py` (`probe/claude-frontier_report/`).

| accuracy | real | shuffled | majority guess | open models, real |
|---|---|---|---|---|
| motion (alternation, speed) | 79% | 53% | 86% | 44-65% |
| static (flight, lean) | 81% | 67% | 71% | 8-38% |
| lean alone | 71% | 71% | 50% | 29-50% |
| speed alone | 67% | 21% | 88% | 8-13% |

Real beats shuffled on motion (12 vs 1 discordant pairs, McNemar p = 0.003),
the order signature none of the open models showed. Its answers follow the
clip, not a prior (e.g. "fast" 13 times, "together" 2). It still does not beat
the majority guess on motion, because 86% of the motion answers are one class.
Caveats: exploratory, n = 24 clips, an agent harness rather than a fixed API
model, and the probe sees the frames as separate images. So the bottleneck is
the open models we can host, not the renders.

## Stage 2a: shaping strength (hand-written library, outer seed 0, 10 seed pairs)

| total weight | AUC diff vs control [95% CI] | dz | shaping / base reward per step |
|---|---|---|---|
| 1 | +203 [-367, 904] | 0.18 | 0.02 |
| 3 | -81 [-526, 418] | -0.10 | 0.06 |
| 10 | -16 [-553, 519] | -0.02 | 0.20 |
| 30 | +113 [-503, 762] | 0.11 | 0.59 |

No strength changes return. The shaping does change behaviour, measured on
unshaped rollouts, and the effect grows with strength. At total weight 30:
leg alternation +0.18 (dz 1.47, p = 0.004) and steady pitch +0.16 (dz 1.11,
p = 0.01). Stage 2b used total weight 30 (`DEVIATIONS.md` #1).

## Stage 2b: main screen (outer seeds 10 and 20, 20 seed pairs per arm, total weight 30)

| arm | AUC diff vs control [95% CI] | dz | wins |
|---|---|---|---|
| visual (Gemma, real frames) | -28 [-350, 290] | -0.04 | 9/20 |
| blank | -232 [-497, 44] | -0.36 | 7/20 |
| shuffled | -126 [-388, 152] | -0.20 | 6/20 |
| text | +45 [-239, 337] | 0.07 | 9/20 |
| hand | -265 [-542, -2] | -0.42 | 5/20 |
| velocity only | -111 [-364, 148] | -0.18 | 7/20 |
| dummy (task-irrelevant) | -37 [-320, 277] | -0.05 | 7/20 |

**Pre-registered decisions:**

| hypothesis | result |
|---|---|
| H1: visual beats control | fail |
| H2: the single-draw picks differ (visual vs blank / shuffled / text) | fail on all three (Holm p = 1.0) |
| H3: visual beats velocity and the scale-matched dummy | not evaluable |
| Stage 3 gate | not passed, so Stage 3 was not launched |

H3 is not evaluable because the dummy's realized per-component shaping was 5.6x
the visual library's. That tripped the pre-registered factor-2 scale check. The
raw differences were nil anyway: vs dummy +9, vs velocity +83.

**Mechanism (component means on unshaped rollouts, arm vs control):**

- **hand:** leg alternation +0.12 (dz 1.30, p = 4e-5). This replicates Stage 2a on
  fresh seeds.
- **blank:** pitch stability +0.14 (dz 0.79, p = 0.003).
- **visual:** no component moved (largest |dz| 0.20). Its components are
  slow-changing posture potentials, so at total weight 30 its realized shaping was
  only about 2% of the base reward per component.
- **text:** no component moved, although its shaping averaged 3.9x the base
  reward. Its components track joint velocities, and PBRS of a fast-changing
  potential largely cancels.

**H2-library (exploratory):** the library is the unit here, with 3 draws per mode on outer seed 10. Mean AUC diff vs control: visual libraries -134 (SD 117 across draws: -6, -237, -158); text-only libraries -18 (SD 58: +48, -60, -43). The difference is -115 (exact permutation p = 0.30; smallest attainable p is 0.10). Library-to-library variation within a mode is as large as any between-mode difference.

## What this means

1. **VLM-written shaping does not help XQC on Walker2d.** This holds at the
   strength where shaping acts, and it does not depend on whether the VLM saw
   real frames, black frames or no frames.
2. **The allowed open VLMs do not perceive these renders.** Gemma-27B,
   LLaVA-NeXT-Video-7B and Perception-LM-8B are all at or below the majority-guess
   baseline on motion and posture, and give the same answers on real, shuffled and
   black frames. The user was right that Gemma cannot see motion, but neither
   video-native model fixed it.
3. **Reward components work as behaviour knobs.** They steer how the robot moves
   (for example leg alternation, dose-dependent, replicated on fresh seeds)
   without costing return. That makes them candidate fitness-independent
   MAP-Elites axes or style objectives. Hand-written components did this; no VLM
   was needed.
4. **Equal total weight does not mean equal shaping.** A component's realized
   PBRS scale depends on how fast it changes, so future libraries should be
   normalised by realized scale (`aux_audit.json`), not by weight.

## Bugs found and fixed on the way

These are relevant to anyone reusing the Midterm-Merge VLM code.

- **Capture frames:** the capture showed only spawn and end-of-episode frames,
  never mid-run locomotion.
- **Capture telemetry:** torso height was read from `qpos[0]` (x position), and
  the Walker2d-v5 healthy key was wrong.
- **Prompt leak:** the emit prompts still contained the `tanh(v/4)` example behind
  the Oct 19 retraction.
- **Lambda:** `LLMGE_AUX_REWARD_LAM` was forced to 10 on the strength of the
  retracted result, and the reflection prompt reported the wrong lambda.
- **Checkpoint order:** the checkpoint was saved before the VLM step, so a resumed
  run trained on the previous generation's reward.
- **Banned model:** DeepSeek was still in the island LLM list and in the
  unknown-model fallback.
- **Sandbox:** a component could write into the learner's observation.
- **LLaVA-NeXT-Video template:** the model's own chat template silently drops video
  items.
- **Cluster:** JAX jobs could land on AMD GPU nodes and train on the CPU without
  any error. A `scancel` resubmitted the job. The default torch build has no
  kernels for V100 or RTX6000.
