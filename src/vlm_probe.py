"""Direct VLM perception probe on rendered Walker2d-v5 clips (exploratory).

Stage 1 found that Gemma-3 writes alike reward libraries from real, blank and
shuffled frames. Library writing mixes perception with coding ability, so this
probe asks the perception question directly: a model sees ONE captured clip
(no telemetry, no fitness, no gene id, no step numbers) and answers a
multiple-choice question whose answer is computed from the recorded simulator
states over exactly the steps the frames show.

Conditions per clip (the text is byte-identical across them):
    real      the clip's frames in temporal order
    shuffled  the same frames in a seeded random order that is never the
              identity (``frame_order`` records it); the label still says
              "in time order": a model that reads order from the frames should
              do worse here, a model that only sees single frames should not
    blank     the same number of black frames of the same size

Input formats (``--input-format``, as in src/aux_library.py):
    images    one image per frame (Gemma-3 via behavior_observer.HFObserver),
              placed between the label line and the question
    video     the clip as one video (LLaVA-NeXT-Video or Perception-LM via
              aux_library.HFVideoObserver and all of its guards); a request
              carries exactly one video. LLaVA gets it right after the label
              line (VIDEO_CHAT_TEMPLATE); Perception-LM's own template puts it
              before all of the text (same text, so the intro's "frames below"
              then refers to a video above it)
    auto      aux_library.resolve_input_format

Questions (options shuffled per (clip, question, seed); answered by letter).
Kinds: motion = needs the frames' order; event = a change over the clip;
static = answerable from single frames (shuffling should not hurt these).
    alternation (motion)  legs swing in opposite directions vs mostly together:
                          Pearson corr(obs[2] right thigh, obs[5] left thigh)
                          < -0.2 alternate, > 0.2 together, otherwise the clip
                          is dropped from this question (ambiguous); also
                          dropped when either thigh swings < 0.2 rad
                          peak-to-peak (standing still: no visible swing)
    speed (motion)        mean x_velocity: < 0.5 m/s "not moving or very slow",
                          0.5..2.5 "moderate", > 2.5 "fast"; dropped when
                          <= -0.5 (moving backward fits no option)
    flight (static)       both feet off the ground in some frame: yes when the
                          state row of at least one SHOWN frame step has
                          foot_contact == 0 for every foot (an airborne phase
                          that falls between frames is not visible, so it does
                          not count; ``airborne_steps`` over the whole window is
                          recorded beside it)
    fall (event)          yes when the episode terminated within the window or
                          right after it (by the next frame step)
    lean (static)         mean obs[1] (torso pitch): see PITCH SIGN below;
                          |pitch| <= 0.25 rad "roughly upright"
The window is every states.npz row of the clip's episode whose step lies in
[first frame step, last frame step] of that clip, never anything outside it;
every frame step must have its own row (a frame and the row with its step show
the same state, capture_xqc_rollout.py).

PITCH SIGN (verified, see PITCH_FORWARD_SIGN). Walker2d-v5's rooty hinge has
axis (0, 1, 0) (gymnasium assets/walker2d_v5.xml) and obs[1] is its angle
(obs = qpos[1:] ++ qvel): by the right-hand rule a positive angle turns the
torso's +z axis toward +x. MuJoCo agrees: with rooty = +0.66 the top of the
torso capsule is 0.12 m ahead (+x) of its centre, with -0.66 0.12 m behind
(mj_forward on the v5 model). +x is the direction of travel (reward_forward is
the x velocity) and the robot's front (the foot capsules extend from the ankle
toward +x). The frames come from env.render() with gymnasium's default camera,
which for this model is its "track" camera (mode trackcom, xyaxes "1 0 0 0 0 1":
image right = world +x, image up = world +z), and in the Stage 1 captures the
floor slides left between frames of the fast parents. So obs[1] < 0 puts the
top of the torso toward the LEFT of the image, behind the hips: a BACKWARD
lean. The top Stage 1 parents (mean pitch about -0.66) lean backward, not
forward; their frames show the torso's top left of the hips while the floor
moves left. The lean options name the image side as well, so a reader of the
frames does not need the convention.

Prompt: a fixed description (planar biped seen from the side, facing the right
of the image, camera tracking it, leg colours when the capture recorded them),
the label "Frames 1-N in time order:" (images) or "Video of N frames in time
order:" (video), the frames, the question and lettered options. The only
digits in it are 1 and N. One clip per prompt; parents are never mixed.

Records: OUT.jsonl, one per (clip, condition, question), written to
OUT.jsonl.partial as they come and renamed when the run completes; OUT's
``.meta.json`` holds the config, the clips, dropped (clip, question) pairs and
skipped genes. scripts/multiaux/analyze_probe.py reads the jsonl.

Usage (repo root):
    python src/vlm_probe.py --capture-root ROOT --genes-file FILE \
        --model-id google/gemma-3-27b-it --input-format images \
        --conditions real,shuffled,blank --questions all --seed 0 \
        --backend hf --out OUT.jsonl [--temperature 0]

Greedy decoding by default; the model is loaded once. The mock backend imports
only numpy and the standard library (it decodes PNGs itself). Exit status 0 when
every request was answered, 1 when some request failed (recorded in its
record's ``error``) or the run stopped after --max-errors failures, 2 on
misconfiguration.
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime as _dt
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import aux_library as al  # noqa: E402  (numpy + standard library at import time)

SCHEMA = "vlm-probe-v1"
CONDITIONS = ("real", "shuffled", "blank")
QUESTION_IDS = ("alternation", "speed", "flight", "fall", "lean")
LETTERS = "ABCDEFGH"

ALTERNATION_CORR = 0.2      # |corr| at or below this: ambiguous, clip dropped
ALTERNATION_MIN_SWING = 0.2  # rad, peak-to-peak of EACH thigh; below: the legs barely swing, dropped
SPEED_SLOW = 0.5            # m/s; below: not moving or very slow (at or below -SPEED_SLOW: dropped)
SPEED_FAST = 2.5            # m/s; above: fast
LEAN_RAD = 0.25             # |mean pitch| at or below this: roughly upright
#: +1: a positive rooty angle (obs[1]) tilts the top of the torso toward +x, the
#: robot's front and the right of the image (module docstring, PITCH SIGN).
PITCH_FORWARD_SIGN = 1.0
DEFAULT_MIN_FRAMES = 16

SYSTEM_PROMPT = (
    "You answer multiple-choice questions about short rendered clips of a simulated "
    "robot. Base every answer on what the frames show and reply with the letter of one "
    "option only."
)

INTRO = (
    "The frames below are renderings of a simulated two-dimensional (planar) bipedal "
    "walking robot, seen from the side.\n"
    "The robot faces the right side of the image. The camera follows the robot, "
    "so the robot stays near the centre of the view and any forward travel shows "
    "as the checkered floor shifting between frames.\n"
)


class ProbeError(RuntimeError):
    """Misconfiguration or malformed captures; the run must not start."""


@dataclass(frozen=True)
class Question:
    qid: str
    kind: str          # motion | event | static
    text: str
    options: tuple     # ((ground-truth key, option text), ...) in canonical order


QUESTIONS = {
    "alternation": Question(
        "alternation", "motion",
        "Over these frames, do the two legs swing in opposite directions (one forward "
        "while the other goes back) or mostly together?",
        (("alternate", "In opposite directions: one leg swings forward while the other goes back"),
         ("together", "Mostly together: both legs swing forward and back at the same time"))),
    "speed": Question(
        "speed", "motion",
        "How fast is the robot moving forward over these frames?",
        (("slow", "Not moving or very slow"), ("moderate", "Moderate"), ("fast", "Fast"))),
    "flight": Question(
        "flight", "static",
        "In any of these frames, are both feet off the ground at the same time?",
        (("yes", "Yes"), ("no", "No"))),
    "fall": Question(
        "fall", "event",
        "Does the robot fall over during these frames?",
        (("yes", "Yes"), ("no", "No"))),
    "lean": Question(
        "lean", "static",
        "How is the robot's torso (the upper body above the hips) tilted on average over "
        "these frames?",
        (("forward", "Leaning forward: the top of the torso is ahead of the hips, toward the "
                     "right of the image"),
         ("upright", "Roughly upright"),
         ("backward", "Leaning backward: the top of the torso is behind the hips, toward the "
                      "left of the image"))),
}


def seed_int(*parts) -> int:
    """A 31-bit seed derived from ``parts`` (stable across runs and platforms)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# Ground truth (pure functions of the window's states)
# --------------------------------------------------------------------------- #
def gt_alternation(obs: np.ndarray):
    """('alternate' | 'together' | None, values) from the thighs' correlation.

    None (dropped) when either thigh swings less than ALTERNATION_MIN_SWING
    peak-to-peak: a policy that stands still or holds one leg has no visible
    swing, and the correlation of its jitter would decide the answer.
    """
    right, left = np.asarray(obs[:, 2], float), np.asarray(obs[:, 5], float)
    if len(right) < 3:
        return None, {"corr": None, "reason": "fewer than 3 steps"}
    swing = {"swing_right": float(np.ptp(right)), "swing_left": float(np.ptp(left))}
    if min(swing.values()) < ALTERNATION_MIN_SWING:
        return None, dict(swing, corr=None, reason=f"a thigh swings < {ALTERNATION_MIN_SWING} rad "
                                                   "peak-to-peak (no visible leg swing)")
    corr = float(np.corrcoef(right, left)[0, 1])
    if corr < -ALTERNATION_CORR:
        return "alternate", dict(swing, corr=corr)
    if corr > ALTERNATION_CORR:
        return "together", dict(swing, corr=corr)
    return None, dict(swing, corr=corr, reason=f"ambiguous: |corr| <= {ALTERNATION_CORR}")


def gt_speed(x_velocity: np.ndarray):
    """Forward speed bin of the mean x velocity; None (dropped) when the robot moves backward."""
    v = float(np.mean(x_velocity))
    if v <= -SPEED_SLOW:
        return None, {"mean_x_velocity": v, "reason": f"moving backward (mean x velocity <= -{SPEED_SLOW})"}
    key = "slow" if v < SPEED_SLOW else "fast" if v > SPEED_FAST else "moderate"
    return key, {"mean_x_velocity": v}


def gt_flight(foot_contact: np.ndarray, shown=None):
    """'yes' when a SHOWN row (``shown`` mask; default every row) has no foot in contact."""
    contact = np.asarray(foot_contact).reshape(len(foot_contact), -1)
    airborne = np.all(contact == 0, axis=1)
    shown = np.ones(len(contact), bool) if shown is None else np.asarray(shown, bool)
    if shown.shape != airborne.shape:
        raise ProbeError(f"flight: {shown.shape} shown mask for {airborne.shape} rows")
    seen = int(np.sum(airborne & shown))
    return ("yes" if seen else "no"), {"airborne_frames": seen, "n_frames": int(shown.sum()),
                                       "airborne_steps": int(airborne.sum()),
                                       "n_steps": int(len(contact))}


def gt_fall(termination_step: int | None, first: int, last: int, stride: int):
    """Fell = the episode terminated at a window step or before the next frame would have been taken."""
    fell = termination_step is not None and first <= termination_step <= last + stride
    return ("yes" if fell else "no"), {"termination_step": termination_step,
                                       "last_frame_step": last, "frame_stride": stride}


def gt_lean(pitch: np.ndarray):
    p = float(np.mean(pitch))
    forward = PITCH_FORWARD_SIGN * p
    key = "forward" if forward > LEAN_RAD else "backward" if forward < -LEAN_RAD else "upright"
    return key, {"mean_pitch": p}


# --------------------------------------------------------------------------- #
# Clips
# --------------------------------------------------------------------------- #
@dataclass
class Clip:
    clip_id: str              # "<gene_id>/ep<episode>"; never shown to the model
    gene_id: str
    role: str
    episode: int
    capture_dir: str
    frames: list              # [{"step", "file", "path"}], sorted by step
    leg_colors: dict | None
    clip_source: str | None
    episode_return: float | None
    frame_size: tuple         # (width, height) of the video / blank frames
    truth: dict = field(default_factory=dict)   # qid -> (key | None, values)

    @property
    def steps(self) -> list:
        return [f["step"] for f in self.frames]


def read_genes_file(path: str) -> list:
    """[(gene_id, role)] from "<gene> <role> [<run_dir>]" lines (parents format)."""
    genes, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            gene = parts[0]
            if not re.match(r"^[A-Za-z0-9._-]+$", gene) or gene in (".", ".."):
                raise ProbeError(f"{path}:{n}: unsafe gene id {gene!r}")
            if gene in seen:
                raise ProbeError(f"{path}:{n}: gene {gene} listed twice")
            seen.add(gene)
            genes.append((gene, parts[1] if len(parts) > 1 else "probe"))
    if not genes:
        raise ProbeError(f"{path} lists no genes")
    return genes


_STATE_KEYS = ("obs", "step", "episode", "x_velocity", "foot_contact", "terminated")


def load_states(path: str) -> dict:
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in _STATE_KEYS if k not in data.files]
        if missing:
            raise ProbeError(f"{path} lacks {missing}")
        states = {k: np.asarray(data[k]) for k in data.files if k != "foot_geom_names"}
    obs = states["obs"]
    if obs.ndim != 2 or obs.shape[1] < 8:
        raise ProbeError(f"{path}: obs shape {obs.shape}, expected (N, 17)")
    n = obs.shape[0]
    for k in _STATE_KEYS[1:]:
        if len(states[k]) != n:
            raise ProbeError(f"{path}: {k} has {len(states[k])} rows, obs has {n}")
    return states


def clip_truth(states: dict, episode: int, steps: Sequence[int]) -> dict:
    """Ground truth for every question from the rows of ``episode`` with step in [min, max]."""
    first, last = int(min(steps)), int(max(steps))
    diffs = np.diff(sorted(steps))
    stride = int(np.median(diffs)) if len(diffs) else 1
    ep = np.asarray(states["episode"]) == episode
    step = np.asarray(states["step"])
    rows = ep & (step >= first) & (step <= last)
    if not rows.any():
        raise ProbeError(f"states.npz has no rows for episode {episode} steps {first}..{last}")
    obs = np.asarray(states["obs"], float)[rows]
    window_steps = step[rows]
    if len(set(window_steps.tolist())) != len(window_steps):
        raise ProbeError(f"states.npz repeats steps of episode {episode} in {first}..{last}")
    absent = sorted(set(int(s) for s in steps) - set(window_steps.tolist()))
    if absent:
        raise ProbeError(f"states.npz has no row for frame steps {absent[:5]} of episode {episode}")
    shown = np.isin(window_steps, np.asarray(steps, dtype=window_steps.dtype))
    term = step[ep & (np.asarray(states["terminated"]) == 1)]
    termination = int(term.min()) if len(term) else None
    window = {"first_step": first, "last_step": last, "n_rows": int(rows.sum())}
    truth = {
        "alternation": gt_alternation(obs),
        "speed": gt_speed(np.asarray(states["x_velocity"], float)[rows]),
        "flight": gt_flight(np.asarray(states["foot_contact"])[rows], shown),
        "fall": gt_fall(termination, first, last, stride),
        "lean": gt_lean(obs[:, 1]),
    }
    for _, values in truth.values():
        values.update(window)
    return truth


def _frame_size(paths: Sequence[str]) -> tuple:
    sizes = [tuple(al.png_size(p)) for p in paths]
    counts = collections.Counter(sizes)
    best = max(counts.values())
    return next(s for s in sizes if counts[s] == best)


def load_clips(capture_root: str, genes: Sequence[tuple], env_id: str, min_frames: int) -> tuple:
    """(clips, skipped): one clip per (gene, episode) with frames; skipped = [{gene_id, reason}]."""
    clips, skipped = [], []
    for gene, role in genes:
        cdir = os.path.join(capture_root, gene)
        need = [os.path.join(cdir, f) for f in ("manifest.json", "telemetry.json", "states.npz")]
        absent = [os.path.basename(p) for p in need if not os.path.isfile(p)]
        if absent:
            skipped.append({"gene_id": gene, "reason": f"no complete capture ({', '.join(absent)} missing)"})
            continue
        with open(need[1], encoding="utf-8") as fh:
            telemetry = json.load(fh)
        if telemetry.get("env") and telemetry["env"] != env_id:
            raise ProbeError(f"{gene} was captured on {telemetry['env']}, not {env_id}")
        states = load_states(need[2])
        episodes = {int(e.get("index", i)): e for i, e in enumerate(telemetry.get("episodes") or [])
                    if isinstance(e, dict)}
        by_ep = collections.defaultdict(list)
        for entry in telemetry.get("frames") or []:
            if "file" not in entry or "step" not in entry:
                raise ProbeError(f"{need[1]}: frame entry without file/step: {entry}")
            by_ep[int(entry.get("episode", 0))].append(
                {"step": int(entry["step"]), "file": entry["file"],
                 "path": os.path.join(cdir, entry["file"])})
        if not by_ep:
            skipped.append({"gene_id": gene, "reason": "capture has no frames"})
            continue
        for ep in sorted(by_ep):
            frames = sorted(by_ep[ep], key=lambda f: f["step"])
            clip_id = f"{gene}/ep{ep}"
            if len({f["step"] for f in frames}) != len(frames):
                raise ProbeError(f"{clip_id}: repeated frame steps")
            if len(frames) < min_frames:
                skipped.append({"gene_id": gene, "clip_id": clip_id,
                                "reason": f"{len(frames)} frames < --min-frames {min_frames} "
                                          "(a short clip's label would reveal an early fall)"})
                continue
            missing = [f["path"] for f in frames if not os.path.isfile(f["path"])]
            if missing:
                raise ProbeError(f"{clip_id}: frame files missing, e.g. {missing[0]}")
            summary = episodes.get(ep, {})
            ret = summary.get("return")
            clip = Clip(clip_id=clip_id, gene_id=gene, role=role, episode=ep, capture_dir=cdir,
                        frames=frames, leg_colors=telemetry.get("leg_colors") or None,
                        clip_source=summary.get("clip_source"),
                        episode_return=float(ret) if isinstance(ret, (int, float)) else None,
                        frame_size=_frame_size([f["path"] for f in frames]))
            clip.truth = clip_truth(states, ep, clip.steps)
            tel_term = summary.get("termination_step")
            got = clip.truth["fall"][1]["termination_step"]
            if summary.get("terminated") is not None and bool(summary["terminated"]) != (got is not None):
                raise ProbeError(f"{clip_id}: telemetry says terminated={summary['terminated']} but "
                                 f"states.npz termination step is {got}")
            if tel_term is not None and got is not None and int(tel_term) != got:
                raise ProbeError(f"{clip_id}: termination step {tel_term} in telemetry, {got} in states.npz")
            clip.truth["fall"][1]["clip_source"] = clip.clip_source
            clips.append(clip)
    return clips, skipped


# --------------------------------------------------------------------------- #
# Prompts and frame plans
# --------------------------------------------------------------------------- #
def leg_colour_sentence(leg_colors: dict | None) -> str:
    if not leg_colors:
        return ""
    parts = [f"the {limb} is {colour}" for colour, limb in sorted(leg_colors.items(), key=lambda kv: kv[1])]
    return "The legs are painted so they can be told apart: " + "; ".join(parts) + ".\n"


def frame_label(n: int, input_format: str) -> str:
    if input_format == "video":
        return f"Video of {n} frames in time order:"
    return f"Frames 1-{n} in time order:"


def option_order(seed: int, clip_id: str, qid: str, k: int) -> list:
    """Shown order of the canonical options: fixed per (clip, question, seed), same in every condition."""
    return np.random.default_rng(seed_int(seed, "options", clip_id, qid)).permutation(k).tolist()


def frame_order(seed: int, clip_id: str, n: int) -> list:
    """The shuffled condition's order (indices into the clip's frames); never the identity."""
    return al.shuffle_order(n, seed_int(seed, "frames", clip_id))


@dataclass
class Request:
    system: str
    before: str          # ends with label + "\n"; the frames follow it
    label: str
    after: str           # the question and the lettered options
    frames: list         # paths, in shown order
    frame_size: tuple
    n_options: int
    seed: int            # sampling seed (used only when temperature > 0)


def question_block(question: Question, order: Sequence[int]) -> tuple:
    """(text after the frames, shown option keys, shown option texts)."""
    keys = [question.options[i][0] for i in order]
    texts = [question.options[i][1] for i in order]
    lines = ["", f"Question: {question.text}"]
    lines += [f"{LETTERS[j]}. {t}" for j, t in enumerate(texts)]
    lines.append("Answer with a single letter.")
    return "\n".join(lines), keys, texts


def plan_frames(clip: Clip, condition: str, seed: int, blank_dir: str) -> tuple:
    """(paths in shown order, frame_order or None, blank?)."""
    paths = [f["path"] for f in clip.frames]
    if condition == "real":
        return paths, list(range(len(paths))), False
    if condition == "shuffled":
        order = frame_order(seed, clip.clip_id, len(paths))
        return [paths[i] for i in order], order, False
    if condition == "blank":
        black = al._blank_frame(blank_dir, *clip.frame_size)  # pylint: disable=protected-access
        return [black] * len(paths), None, True
    raise ProbeError(f"unknown condition {condition!r}")


def build_request(clip: Clip, question: Question, frames: Sequence[str], input_format: str,
                  seed: int) -> tuple:
    """(Request, shown option keys, shown option texts)."""
    order = option_order(seed, clip.clip_id, question.qid, len(question.options))
    after, keys, texts = question_block(question, order)
    label = frame_label(len(frames), input_format)
    before = INTRO + leg_colour_sentence(clip.leg_colors) + "\n" + label + "\n"
    req = Request(system=SYSTEM_PROMPT, before=before, label=label, after=after, frames=list(frames),
                  frame_size=tuple(clip.frame_size), n_options=len(keys),
                  seed=seed_int(seed, "sample", clip.clip_id, question.qid))
    return req, keys, texts


# --------------------------------------------------------------------------- #
# Request layouts and guards (shared by the mock and the real backends)
# --------------------------------------------------------------------------- #
def image_messages(req: Request) -> list:
    """System turn + one user turn: text, every frame as an image item in shown order, question."""
    content = ([{"type": "text", "text": req.before}]
               + [{"type": "image", "image": p} for p in req.frames]
               + [{"type": "text", "text": req.after}])
    return [{"role": "system", "content": [{"type": "text", "text": req.system}]},
            {"role": "user", "content": content}]


def check_image_messages(messages: Sequence[dict], n_frames: int) -> None:
    """One user turn whose images are exactly the clip's n frames, contiguous, after the label."""
    users = [m for m in messages if m["role"] == "user"]
    if len(users) != 1:
        raise ProbeError(f"expected one user turn, got {len(users)}")
    kinds = [item["type"] for item in users[0]["content"]]
    if kinds != ["text"] + ["image"] * n_frames + ["text"]:
        raise ProbeError(f"user turn layout {kinds} is not text, {n_frames} images, text")
    for item in users[0]["content"]:
        if item["type"] == "text":
            for token in (al.IMAGE_TOKEN, al.VIDEO_TOKEN, "<start_of_image>"):
                if token in item["text"]:
                    raise ProbeError(f"the prompt text contains the literal token {token!r}")


def video_plan(req: Request) -> tuple:
    """(segments, clips) for aux_library.build_video_request: one video, right after the label."""
    return [req.before, req.after], [{"video_index": 1, "label": req.label, "paths": list(req.frames)}]


def check_video_request_info(info: dict | None, n_frames: int, tokens_per_frame: int | None) -> None:
    """HFVideoObserver.last_request_info must show one video of n frames (and the expected tokens)."""
    if not info:
        raise ProbeError("the video observer recorded no request info")
    if info.get("frames_per_video") != [n_frames]:
        raise ProbeError(f"expected one video of {n_frames} frames, got {info.get('frames_per_video')}")
    runs = info.get("video_tokens_per_video") or []
    shape = info.get("pixel_values_videos_shape") or []
    if len(runs) != 1 or len(shape) != 5 or shape[0] != 1 or shape[1] != n_frames:
        raise ProbeError(f"expected one video token run and pixel_values_videos (1, {n_frames}, C, H, W); "
                         f"got runs {runs}, shape {shape}")
    if tokens_per_frame and info.get("video_tokens_per_frame") != tokens_per_frame:
        raise ProbeError(f"{info.get('video_tokens_per_frame')} video tokens per frame, expected "
                         f"{tokens_per_frame} (--video-tokens-per-frame)")


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class MockBackend:
    """Deterministic stand-in (numpy only). Builds the same request layouts and runs the same
    checks as the real backends, then answers a letter derived from the pixels and the question."""

    name = "mock"

    def __init__(self, input_format: str):
        self.input_format = input_format
        self.info = {"observer": "vlm_probe.MockBackend", "input_format": input_format}
        self._frames: dict = {}
        self.requests: list = []      # (layout summary) per call, for tests

    def _load(self, path: str, size: Sequence[int]) -> np.ndarray:
        key = (path, tuple(int(s) for s in size))
        if key not in self._frames:
            self._frames[key] = al.mock_load_frame(path, size)
        return self._frames[key]

    def answer(self, req: Request, temperature: float, top_p: float) -> tuple:
        n = len(req.frames)
        if self.input_format == "video":
            segments, clips = video_plan(req)
            messages, videos = al.build_video_request(req.system, segments, clips, req.frame_size,
                                                      self._load)
            prompt = al.render_video_chat(messages)
            al.check_video_prompt(prompt, [req.label])
            width, height = req.frame_size
            if len(videos) != 1 or videos[0].shape != (n, height, width, 3):
                raise ProbeError(f"expected one ({n}, {height}, {width}, 3) video, got "
                                 f"{[v.shape for v in videos]}")
            arrays = list(videos[0])
            info = {"n_videos": 1, "video_shape": list(videos[0].shape),
                    "video_tokens_in_prompt": prompt.count(al.VIDEO_TOKEN)}
        else:
            messages = image_messages(req)
            check_image_messages(messages, n)
            arrays = [self._load(p, req.frame_size) for p in req.frames]
            info = {"n_images": n}
        self.requests.append({"frames": list(req.frames), **info})
        digest = hashlib.sha256()
        for a in arrays:
            digest.update(np.ascontiguousarray(a).tobytes())
        digest.update(req.after.encode("utf-8"))
        return LETTERS[int(digest.hexdigest()[:8], 16) % req.n_options], info


class HFImageBackend:
    """Gemma-3 (or any image-text model behavior_observer.HFObserver loads), one image per frame."""

    name = "hf"

    def __init__(self, model_id: str, revision: str, dtype: str, max_new_tokens: int):
        for path in (al.REPO_ROOT, os.path.join(al.REPO_ROOT, "src")):
            if path not in sys.path:
                sys.path.insert(0, path)
        import transformers  # observer env only
        from behavior_observer import HFObserver
        print(f"[vlm_probe] loading {model_id}@{revision} ({dtype}) as an image model", flush=True)
        self.observer = HFObserver(model_id, revision, dtype=dtype, max_new_tokens=max_new_tokens)
        processor = self.observer.processor
        # The token the chat template writes once per image item (Gemma-3: boi_token
        # "<start_of_image>"; LLaVA / Qwen-VL style processors: image_token). Without
        # one, a template that drops images could not be told apart: refuse.
        self.boi_token = getattr(processor, "boi_token", None) or getattr(processor, "image_token", None)
        if not self.boi_token:
            raise ProbeError(f"{type(processor).__name__} of {model_id} has no boi_token or image_token, "
                             "so the probe cannot check that every frame reaches the prompt")
        self.info = {"observer": "behavior_observer.HFObserver",
                     "processor_class": type(processor).__name__,
                     "transformers_version": transformers.__version__, "dtype": dtype,
                     "image_start_token": self.boi_token}

    def answer(self, req: Request, temperature: float, top_p: float) -> tuple:
        n = len(req.frames)
        messages = image_messages(req)
        check_image_messages(messages, n)
        if self.boi_token in req.system + req.before + req.after:
            raise ProbeError(f"the prompt text contains the literal token {self.boi_token!r}")
        info = {"n_images": n}
        # HFObserver._generate renders the same template; if rendering raised there it
        # would fall back to a plain-text prompt, so it is rendered (and counted) here first.
        rendered = self.observer.processor.apply_chat_template(
            copy.deepcopy(messages), tokenize=False, add_generation_prompt=True)
        count = rendered.count(self.boi_token)
        if count != n:
            raise ProbeError(f"the chat template rendered {count} {self.boi_token} for {n} frames")
        info["image_start_tokens"] = count
        with al._sampling_env(temperature, top_p, req.seed):  # pylint: disable=protected-access
            text = self.observer._generate(messages)  # pylint: disable=protected-access
        return text, info


class HFVideoBackend:
    """LLaVA-NeXT-Video or Perception-LM through aux_library.HFVideoObserver: one video per request, all its guards."""

    name = "hf"

    def __init__(self, model_id: str, revision: str, dtype: str, max_new_tokens: int,
                 tokens_per_frame: int | None = None):
        print(f"[vlm_probe] loading {model_id}@{revision} ({dtype}) as a video model", flush=True)
        self.observer = al.HFVideoObserver(model_id, revision, dtype=dtype, max_new_tokens=max_new_tokens)
        self.tokens_per_frame = tokens_per_frame
        self.info = dict(self.observer.info, expected_video_tokens_per_frame=tokens_per_frame)

    def answer(self, req: Request, temperature: float, top_p: float) -> tuple:
        segments, clips = video_plan(req)
        with al._sampling_env(temperature, top_p, req.seed):  # pylint: disable=protected-access
            text = self.observer.observe(req.system, segments, clips, req.frame_size)
        info = self.observer.last_request_info
        check_video_request_info(info, len(req.frames), self.tokens_per_frame)
        return text, info


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
def _short(option_text: str) -> str:
    return option_text.split(":")[0].strip().lower()


_NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|without|isn't|aren't|doesn't|don't|didn't|"
                       r"wasn't|weren't|cannot|can't)\b|n't\b")


def _option_text_letter(s: str, option_texts: Sequence[str]) -> str | None:
    """The letter of the one option whose text the reply names, un-negated; None otherwise.

    A reply naming two options ("moderately fast", "yes and no") or negating
    the one it names ("not moving fast") gives None: it is flagged, not guessed.
    """
    low = s.lower()
    shorts = [_short(t) for t in option_texts]
    named = []
    for j, short in enumerate(shorts):
        # Long option words also count as a prefix ("moderately" names "moderate").
        tail = r"(?![a-z])" if len(short) < 4 else ""
        named += [(j, m.start()) for m in re.finditer(r"(?<![a-z])" + re.escape(short) + tail, low)]
    if len({j for j, _ in named}) != 1:
        return None
    for j, start in named:
        before = " ".join(low[:start].split()[-3:])
        if _NEGATION.search(before):
            return None
    return LETTERS[named[0][0]]


def _lone_letter(s: str, valid: str) -> str | None:
    """The one capital option letter standing alone in the reply ("I'd say B.").

    Two different capitals ("A or B"), a letter outside the options, or only an
    "A" followed by a lower-case word (the article: "A robot ...") give None.
    """
    letters, article_only = set(), True
    for m in re.finditer(r"(?<![A-Za-z0-9])([A-H])(?![A-Za-z0-9])", s):
        letters.add(m.group(1))
        if not (m.group(1) == "A" and re.match(r"\s+[a-z]", s[m.end():])):
            article_only = False
    if len(letters) != 1 or article_only:
        return None
    letter = letters.pop()
    return letter if letter in valid else None


def parse_letter(text: str | None, option_texts: Sequence[str]) -> tuple:
    """(letter | None, how) from a model reply; ``how`` names the rule that matched.

    Rules in order: the reply is one letter ("B", "(B)", "**B**"); it starts
    with a letter followed by punctuation or a line end ("B) fast", "C.\\n...");
    an answer phrase ("The answer is B", "Answer: (c)"); then, from the rest of
    the reply, the one option it names in words and the one capital letter
    standing alone, which must agree when both are present. Anything else is
    "unparsed" (scored wrong and counted by analyze_probe.py).
    """
    if text is None:
        return None, "no reply"
    valid = LETTERS[:len(option_texts)]
    s = text.strip()
    core = re.sub(r"[\s*()\[\].:`'\"<>]", "", s)
    if len(core) == 1 and core.upper() in valid:
        return core.upper(), "single letter"
    m = re.match(r"^[\s*_`(\[<]*([A-H])(?:[.):,\]>*_`]|[ \t]*(?:\n|$))", s)
    if m and m.group(1) in valid:
        return m.group(1), "leading letter"
    m = re.search(r"(?i:\b(?:answer|option)\b)\s*(?:(?i:is)\b)?[\s:*_`(\[]*([A-H])\b", s)
    if m and m.group(1) in valid:
        return m.group(1), "answer phrase"
    m = re.search(r"(?i:\b(?:answer|option)\b)\s*(?:(?i:is)\b)?[\s:*_`(\[]*([a-h])(?=[\s.)\]*_`]*$)", s)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper(), "answer phrase"
    by_text, alone = _option_text_letter(s, option_texts), _lone_letter(s, valid)
    if by_text and alone and by_text != alone:
        return None, "unparsed (letter and option text disagree)"
    if by_text:
        return by_text, "option text"
    if alone:
        return alone, "lone letter"
    return None, "unparsed"


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def _csv(value: str) -> list:
    return [v.strip() for v in value.split(",") if v.strip()]


def meta_path(out: str) -> str:
    return (out[:-len(".jsonl")] if out.endswith(".jsonl") else out) + ".meta.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--capture-root", required=True, help="directory with <gene_id>/ captures")
    p.add_argument("--genes-file", required=True, help='lines "<gene_id> <role> [<run_dir>]"')
    p.add_argument("--model-id", required=True)
    p.add_argument("--model-revision", default="main")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--input-format", default="auto", choices=("auto",) + al.INPUT_FORMATS)
    p.add_argument("--conditions", default=",".join(CONDITIONS), help=f"subset of {','.join(CONDITIONS)}")
    p.add_argument("--questions", default="all", help=f"all or a subset of {','.join(QUESTION_IDS)}")
    p.add_argument("--seed", type=int, default=0, help="option order, frame shuffle and sampling seeds")
    p.add_argument("--backend", default="hf", choices=("hf", "mock"))
    p.add_argument("--out", required=True, help="OUT.jsonl (refused if it exists, unless --overwrite)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default)")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--min-frames", type=int, default=DEFAULT_MIN_FRAMES,
                   help="clips with fewer frames are skipped (their label would give away an early end)")
    p.add_argument("--env-id", default="Walker2d-v5")
    p.add_argument("--video-tokens-per-frame", type=int, default=None,
                   help="video format: fail a request unless the prompt holds exactly this many video "
                        "tokens per frame (LLaVA-NeXT-Video-7B: 144; Perception-LM: 256)")
    p.add_argument("--max-errors", type=int, default=10, help="stop after this many failed requests")
    return p


def make_backend(args, input_format: str):
    if args.backend == "mock":
        return MockBackend(input_format)
    if input_format == "video":
        return HFVideoBackend(args.model_id, args.model_revision, args.dtype, args.max_new_tokens,
                              args.video_tokens_per_frame)
    return HFImageBackend(args.model_id, args.model_revision, args.dtype, args.max_new_tokens)


def _rel(path: str, capture_root: str, out_dir: str) -> str:
    for base in (capture_root, out_dir):
        rel = os.path.relpath(path, base)
        if not rel.startswith(".."):
            return rel
    return path


def run_probe(args, clips: Sequence[Clip], questions: Sequence[str], conditions: Sequence[str],
              input_format: str, backend, out_dir: str, write) -> dict:
    """Ask every (clip, condition, question); ``write(record)`` gets each record. Returns counts."""
    counts = collections.Counter()
    for clip in clips:
        for condition in conditions:
            frames, order, blank = plan_frames(clip, condition, args.seed, out_dir)
            for qid in questions:
                question = QUESTIONS[qid]
                truth_key, values = clip.truth[qid]
                if truth_key is None:
                    continue
                req, keys, texts = build_request(clip, question, frames, input_format, args.seed)
                record = {
                    "schema": SCHEMA, "model_id": args.model_id, "model_revision": args.model_revision,
                    "backend": backend.name, "input_format": input_format, "seed": args.seed,
                    "temperature": args.temperature, "top_p": args.top_p,
                    "clip_id": clip.clip_id, "gene_id": clip.gene_id, "role": clip.role,
                    "episode": clip.episode, "clip_source": clip.clip_source,
                    "episode_return": clip.episode_return, "frame_steps": clip.steps,
                    "n_frames": len(frames), "condition": condition, "frame_order": order,
                    "blank": blank, "frames_shown": [_rel(p, args.capture_root, out_dir) for p in frames],
                    "question": qid, "kind": question.kind, "question_text": question.text,
                    "options": texts, "option_keys": keys,
                    "correct_letter": LETTERS[keys.index(truth_key)], "correct_key": truth_key,
                    "ground_truth": dict(values, key=truth_key),
                    "system_prompt": req.system, "prompt_before": req.before, "prompt_after": req.after,
                    "prompt_sha256": hashlib.sha256((req.system + "\x00" + req.before + "\x00"
                                                     + req.after).encode("utf-8")).hexdigest(),
                    "raw_answer": None, "parsed_letter": None, "parsed_key": None, "parsed_by": None,
                    "correct": None, "error": None, "request": None,
                }
                try:
                    text, info = backend.answer(req, args.temperature, args.top_p)
                    letter, how = parse_letter(text, texts)
                    record.update(raw_answer=text, parsed_letter=letter, parsed_by=how, request=info,
                                  parsed_key=keys[LETTERS.index(letter)] if letter else None,
                                  correct=letter == record["correct_letter"])
                    counts["answered"] += 1
                    counts["correct"] += int(record["correct"])
                    counts["unparsed"] += int(letter is None)
                except Exception as exc:  # pylint: disable=broad-except
                    record["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                    counts["errors"] += 1
                    print(f"[vlm_probe] {clip.clip_id} {condition} {qid}: {record['error']}", flush=True)
                write(record)
                if counts["errors"] >= args.max_errors:
                    counts["aborted"] = 1
                    return counts
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    conditions = _csv(args.conditions)
    if not conditions or any(c not in CONDITIONS for c in conditions) or len(set(conditions)) != len(conditions):
        parser.error(f"--conditions must be distinct entries of {CONDITIONS}, got {args.conditions!r}")
    questions = list(QUESTION_IDS) if args.questions == "all" else _csv(args.questions)
    if not questions or any(q not in QUESTIONS for q in questions) or len(set(questions)) != len(questions):
        parser.error(f"--questions must be all or distinct entries of {QUESTION_IDS}, got {args.questions!r}")
    if args.min_frames < 2:
        parser.error("--min-frames must be >= 2 (a one-frame clip cannot be shuffled)")
    if args.temperature < 0 or not 0 < args.top_p <= 1 or args.max_new_tokens < 1 or args.max_errors < 1:
        parser.error("need --temperature >= 0, 0 < --top-p <= 1, --max-new-tokens >= 1, --max-errors >= 1")
    if not os.path.isdir(args.capture_root):
        parser.error(f"--capture-root {args.capture_root} is not a directory")
    if os.path.exists(args.out) and not args.overwrite:
        parser.error(f"--out {args.out} exists (pass --overwrite to replace it)")
    out_dir = os.path.dirname(os.path.abspath(args.out))

    try:
        input_format, reason = al.resolve_input_format(args.input_format, args.model_id, args.backend,
                                                       args.model_revision)
        print(f"[vlm_probe] input format: {input_format} ({reason})", flush=True)
        genes = read_genes_file(args.genes_file)
        clips, skipped = load_clips(args.capture_root, genes, args.env_id, args.min_frames)
        for s in skipped:
            print(f"[vlm_probe] skipped {s.get('clip_id', s['gene_id'])}: {s['reason']}", flush=True)
        if not clips:
            raise ProbeError("no usable clip (see the skipped lines above)")
        os.makedirs(out_dir, exist_ok=True)
        # Build every request once before loading a model: layout errors fail here.
        for clip in clips:
            for condition in conditions:
                frames, _, _ = plan_frames(clip, condition, args.seed, out_dir)
                for qid in questions:
                    req, _, _ = build_request(clip, QUESTIONS[qid], frames, input_format, args.seed)
                    if input_format == "video":
                        segments, vclips = video_plan(req)
                        al.build_video_request(req.system, segments, vclips, req.frame_size,
                                               lambda path, size: np.zeros((size[1], size[0], 3), np.uint8))
                    else:
                        check_image_messages(image_messages(req), len(frames))
    except (ProbeError, al.EmitError, OSError, ValueError) as exc:
        print(f"[vlm_probe] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2

    dropped = [{"clip_id": c.clip_id, "question": q, "reason": c.truth[q][1].get("reason"),
                "values": c.truth[q][1]} for c in clips for q in questions if c.truth[q][0] is None]
    for d in dropped:
        print(f"[vlm_probe] {d['clip_id']} dropped from {d['question']}: {d['reason']}", flush=True)
    print(f"[vlm_probe] {len(clips)} clips x {len(conditions)} conditions x {len(questions)} questions "
          f"({len(dropped)} ambiguous (clip, question) pairs dropped)", flush=True)

    try:
        backend = make_backend(args, input_format)
    except ProbeError as exc:
        print(f"[vlm_probe] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    partial = args.out + ".partial"
    with open(partial, "w", encoding="utf-8") as fh:
        def write(record):
            fh.write(json.dumps(record) + "\n")
            fh.flush()
        counts = run_probe(args, clips, questions, conditions, input_format, backend, out_dir, write)
    meta = {
        "schema": SCHEMA, "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "model_id": args.model_id, "model_revision": args.model_revision, "backend": args.backend,
        "input_format": input_format, "input_format_requested": args.input_format,
        "input_format_reason": reason, "backend_info": getattr(backend, "info", None),
        "conditions": conditions, "questions": questions, "seed": args.seed,
        "temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
        "min_frames": args.min_frames, "system_prompt": SYSTEM_PROMPT,
        "thresholds": {"alternation_abs_corr": ALTERNATION_CORR,
                       "alternation_min_swing_rad": ALTERNATION_MIN_SWING, "speed_slow_mps": SPEED_SLOW,
                       "speed_fast_mps": SPEED_FAST, "lean_rad": LEAN_RAD,
                       "pitch_forward_sign": PITCH_FORWARD_SIGN},
        "clips": [{"clip_id": c.clip_id, "gene_id": c.gene_id, "role": c.role, "episode": c.episode,
                   "frame_steps": c.steps, "clip_source": c.clip_source,
                   "episode_return": c.episode_return, "frame_size": list(c.frame_size),
                   "truth": {q: dict(v, key=k) for q, (k, v) in c.truth.items()}} for c in clips],
        "dropped": dropped, "skipped": skipped, "counts": dict(counts),
        "complete": not counts.get("aborted"),
    }
    al._write_json(meta_path(args.out), meta)  # pylint: disable=protected-access
    if counts.get("aborted"):
        print(f"[vlm_probe] ERROR: stopped after {counts['errors']} failed requests; partial records "
              f"in {partial}", file=sys.stderr, flush=True)
        return 1
    os.replace(partial, args.out)
    answered = counts.get("answered", 0)
    print(f"[vlm_probe] {answered} answered ({counts.get('correct', 0)} correct, "
          f"{counts.get('unparsed', 0)} unparsed), {counts.get('errors', 0)} failed -> {args.out}",
          flush=True)
    return 1 if counts.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
