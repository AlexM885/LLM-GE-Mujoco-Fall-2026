"""VLM-authored auxiliary reward LIBRARIES for the multi-aux experiment.

A vision-language model (Gemma-3) looks at rendered rollouts of good ("top")
and bad ("bottom") parents and writes a library of named reward components,
each a sandboxed state potential ``def aux_reward(obs, action, info)`` with
values in [0, 1]. Training adds ``sum_k w_k * PBRS(Phi_k)`` to the reward (see
sota/XQC/xqc/envs/multi_aux.py); evolution tunes the weights per gene.

The point of the experiment is to test whether the VLM's FRAMES matter, so one
process loads the model once and produces libraries under several conditions
that differ only in the images:

    visual    the real frames, each parent's frames in temporal order, labelled
    blank     the same number of images, all black, identical labels (controls
              for the mere presence of image tokens)
    shuffled  the same real frames permuted across parents and time with a
              fixed RNG, identical labels (controls for "any robot pictures")
    text      no images; the prompt says the frames are withheld

All conditions get byte-identical telemetry and state-range text, and the same
sampling seeds (seed_base + sample index), so sample k of every mode differs
only in what the images show.

Input formats (``--input-format``, recorded in every library and summary.json):

    images    each frame is a separate image after the prompt text (Gemma-3
              via behavior_observer.HFObserver). An image model has no frame
              order encoding, so it cannot perceive motion across frames.
    video     one video per parent for a video-native model (LLaVA-NeXT-Video
              via HFVideoObserver below), each placed right after its label.
              Perception-LM is also supported, one clip per request only: its
              chat template puts the video before all text.
              Same mode semantics: visual = the parent's frames in order;
              blank = an all-black clip of the same length and size; shuffled
              = the image path's permuted frame assignment, slot for slot,
              cut into per-parent clips (image_order records the truth as for
              images); text = no videos.
    auto      (default) video when the model id contains "video" (any case)
              or, for --backend hf, a config.json architectures name contains
              "Video" or starts with "PerceptionLM"; images otherwise.

Within one input format visual/blank/shuffled get byte-identical text. The
image format's prompts are unchanged; the video format's text mode differs from
the image format's text mode only in the line saying no videos/images are
available ("VIDEOS ... No videos" instead of "IMAGES ... No images").

Why the checks below exist:

- The old single-snippet prompt (templates/AuxReward/emit_walker2d.txt)
  contained worked formulas that Gemma copied verbatim, so the "VLM" reward
  was really the prompt author's. The library prompts contain no formula or
  code examples, and every component is flagged when its normalised AST equals
  a legacy example (``matches_legacy_example``) or a hand-library component
  (``matches_hand``), so copy rates can be compared across modes.
- PBRS needs state-only potentials, and the wrapper evaluates components on
  the RESET info too, so a component may read only ``obs`` and the info keys
  present at both reset and step (Walker2d-v5: x_position; HalfCheetah-v4:
  none). Assigning into ``obs``/``info`` is rejected: the sandbox would allow
  it and it would corrupt the learner's observation.
- Components are run on up to 2000 states recorded from the parents
  (states.npz written by the capture script; synthetic states around typical
  ranges when none exist, flagged ``synthetic``). Components that fail on more
  than 1% of states, are constant, or put more than 5% of values outside
  [0, 1] are rejected: training clips values to [-1, 1], so an out-of-range
  component would be silently distorted.
- One repair round asks for replacements, listing every rejection reason.
- There is NO fallback library. A sample with fewer than three valid
  components is written with ``usable: false`` and an empty ``components``
  list (its valid components are kept under ``unused_valid_components``), so
  load_library refuses it instead of training a degraded arm.

Runs in the VLM observer env (src/observer_env: torch, transformers, pillow;
no gymnasium/jax), so this module must not import xqc.envs; it loads the
standalone sandbox copy sota/MujocoRL/aux_reward_sandbox.py by path. The mock
backend imports nothing beyond numpy and the standard library, in both input
formats (it decodes PNG frames itself and builds the same video request).

Usage (from the repo root)::

    python src/aux_library.py --capture-root ROOT \
        --top-gene-ids A,B --bottom-gene-ids C,D --env-id Walker2d-v5 \
        --modes visual,blank,shuffled,text --samples 4 \
        --temperature 0.7 --top-p 0.95 --seed-base 0 \
        --model-id google/gemma-3-27b-it --backend hf --out-dir OUT
    # video-native model: same flags, --model-id llava-hf/LLaVA-NeXT-Video-7B-32K-hf
    # (--input-format auto picks video from the id)

Outputs ``OUT/library_<mode>_s<k>.json`` (schema aux-reward-library-v1 plus
provenance) and ``OUT/summary.json``. Exit status 1 when no library at all was
usable, 2 on misconfiguration.
"""

from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import copy
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import struct
import sys
import time
import traceback
import zlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEMPLATE_DIR = os.path.join(REPO_ROOT, "templates", "AuxReward")
SANDBOX_PATH = os.path.join(REPO_ROOT, "sota", "MujocoRL", "aux_reward_sandbox.py")
HAND_LIBRARY_PATHS = tuple(
    os.path.join(REPO_ROOT, "sota", "XQC", "aux_libraries", name)
    for name in ("hand_walker2d.json", "hand_halfcheetah.json"))


def _load_sandbox():
    # Loaded by file path under a private name: putting sota/MujocoRL on
    # sys.path would let its eval.py / network.py shadow other modules.
    spec = importlib.util.spec_from_file_location("_llmge_aux_reward_sandbox", SANDBOX_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_sandbox = _load_sandbox()

# Must equal xqc.envs.multi_aux.LIBRARY_SCHEMA / NAME_RE / MAX_COMPONENTS
# (checked by sota/XQC/tests/test_aux_library.py; not imported, see above).
LIBRARY_SCHEMA = "aux-reward-library-v1"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
MAX_COMPONENTS = 8

PROMPT_REVISION = "library-v1"
MODES = ("visual", "blank", "shuffled", "text")
IMAGE_MODES = ("visual", "blank", "shuffled")
INPUT_FORMATS = ("images", "video")
#: Used when a video checkpoint's config names no architecture.
DEFAULT_VIDEO_MODEL_CLASS = "LlavaNextVideoForConditionalGeneration"
VIDEO_TOKEN = "<video>"
IMAGE_TOKEN = "<image>"

#: Chat template for the video input format. It is the format of
#: llava-hf/LLaVA-NeXT-Video-7B-32K-hf's own chat_template.json (Mistral
#: [INST], system turn in <<SYS>> tags, no BOS: the tokenizer adds it), with
#: one change: the user turn's items are rendered IN ORDER, a video item as
#: "<video>". The shipped template renders only image items, all of them
#: before all text, and drops video items, so with it the prompt would carry
#: no video at all. HFVideoObserver checks at load time that the checkpoint's
#: template frames a text-only conversation exactly like this one, and before
#: every call that the rendered prompt equals render_video_chat().
VIDEO_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{ '<<SYS>>\\n' + message['content'][0]['text'] + '\\n<</SYS>>\\n\\n' }}"
    "{%- elif message['role'] == 'user' -%}"
    "{{ '[INST] ' }}"
    "{%- for item in message['content'] -%}"
    "{%- if item['type'] == 'text' -%}{{ item['text'] }}"
    "{%- elif item['type'] == 'video' -%}{{ '<video>' }}"
    "{%- elif item['type'] == 'image' -%}{{ '<image>' }}"
    "{%- else -%}{{ raise_exception('unknown content type ' + item['type']) }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{{ ' [/INST]' }}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{ ' ' + message['content'][0]['text'] + '</s> ' }}"
    "{%- else -%}{{ raise_exception('Only system, user and assistant roles are supported!') }}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

#: Perception-LM (facebook/Perception-LM-*). Its processor's video and image
#: tokens; the second chat format HFVideoObserver supports.
PLM_VIDEO_TOKEN = "<|video|>"
PLM_IMAGE_TOKEN = "<|image|>"
PLM_PROCESSOR_CLASS = "PerceptionLMProcessor"
#: The system message the Perception-LM template uses when a conversation has none.
PLM_DEFAULT_SYSTEM = ("You are a helpful language and vision assistant. You are able to understand "
                      "the visual content that the user provides, and assist the user with a "
                      "variety of tasks using natural language.")
#: The chat template the Perception-LM checkpoints ship (CHAT_TEMPLATE in
#: transformers' convert_perception_lm_weights_to_hf.py): Llama-3 headers, the
#: system content a plain string (trimmed), and per user turn all image items,
#: then all video items, then every text item trimmed and joined with nothing
#: between them. Videos therefore always precede the text, so a request can
#: carry one clip only (a second clip could not sit next to its label).
#: HFVideoObserver renders with the checkpoint's own template, the format the
#: model was trained on, and checks that it renders like render_plm_chat()
#: (test_aux_library renders this copy with jinja2 against render_plm_chat).
PLM_CHAT_TEMPLATE = (
    "{{- bos_token }}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "    {%- set system_message = messages[0]['content']|trim %}\n"
    "    {%- set messages = messages[1:] %}\n"
    "{%- else %}"
    "    {%- set system_message = '" + PLM_DEFAULT_SYSTEM + "' %}"
    "{%- endif %}"
    "{{- '<|start_header_id|>system<|end_header_id|>\\n\\n' }}"
    "{{- system_message }}"
    "{{- '<|eot_id|>' }}"
    "{%- for message in messages %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' }}"
    "{%- for content in message['content'] | selectattr('type', 'equalto', 'image') %}"
    "{{ '<|image|>' }}"
    "{%- endfor %}"
    "{%- for content in message['content'] | selectattr('type', 'equalto', 'video') %}"
    "{{ '<|video|>' }}"
    "{%- endfor %}"
    "{%- for content in message['content'] | selectattr('type', 'equalto', 'text') %}"
    "{{- content['text'] | trim }}"
    "{%- endfor %}"
    "{{'<|eot_id|>' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
    "{%- endif %}"
)
MIN_USABLE = 3
MAX_VALIDATION_STATES = 2000
MAX_FAIL_RATE = 0.01
MAX_OUTSIDE_UNIT = 0.05
MIN_STD = 1e-4
UNIT_TOL = 1e-6
RAW_RESPONSE_CHARS = 8000

#: Per env id: observation size, action size, and the info keys a component
#: may read (present in BOTH reset info and step info, and recorded by the
#: capture script). Add an env only after checking these against gymnasium.
ENV_SPECS = {
    "Walker2d-v5": {"robot": "walker2d", "obs_dim": 17, "act_dim": 6, "info_keys": ("x_position",)},
    "HalfCheetah-v4": {"robot": "halfcheetah", "obs_dim": 17, "act_dim": 6, "info_keys": ()},
    "HalfCheetah-v5": {"robot": "halfcheetah", "obs_dim": 17, "act_dim": 6, "info_keys": ("x_position",)},
}
INFO_KEY_DOC = {
    "x_position": "torso x position (m); starts near 0 and grows as the robot travels forward",
}

#: Synthetic validation states, used only when no parent has states.npz:
#: (mean, std) per obs index, x_position range, and healthy-range clips.
#: Rough spreads of trained and untrained policies; results are marked
#: ``synthetic`` because they are a weaker check than recorded states.
_SYNTHETIC = {
    "walker2d": {
        "mean": [1.2, 0.0, 0.0, -0.3, 0.0, 0.0, -0.3, 0.0, 2.0, 0.0, 0.0] + [0.0] * 6,
        "std": [0.12, 0.25, 0.5, 0.5, 0.4, 0.5, 0.5, 0.4, 1.5, 0.8, 1.5] + [4.0] * 6,
        "x_position": (0.0, 20.0),
        "clip": {0: (0.8, 2.0), 1: (-1.0, 1.0)},
    },
    "halfcheetah": {
        "mean": [0.0] * 8 + [5.0, 0.0, 0.0] + [0.0] * 6,
        "std": [0.08, 0.25] + [0.5] * 6 + [4.0, 1.0, 2.5] + [8.0] * 6,
        "x_position": (0.0, 300.0),
        "clip": {},
    },
}

def _snippet(*lines: str) -> str:
    return "def aux_reward(obs, action, info):\n" + "".join(f"    {line}\n" for line in lines)


#: Formulas the old single-snippet prompt spelled out and Gemma copied.
#: Components are compared after normalisation (see normalize_code).
LEGACY_EXAMPLE_CODES = {
    "forward_tanh_info": _snippet('v = float(info["x_velocity"])', "return float(np.tanh(v / 4.0))"),
    "forward_tanh_obs": _snippet("return float(np.tanh(obs[8] / 4.0))"),
    "upright_exp": _snippet("return float(np.exp(-np.square(obs[1])))"),
    "pitch_rate_exp": _snippet("return float(np.exp(-np.square(obs[10])))"),
    "leg_symmetry_exp": _snippet("asym = float(np.sum(np.abs(obs[2:5] - obs[5:8])))",
                                 "return float(np.exp(-asym))"),
    "stride_phase_sin": _snippet("return float(np.sin(obs[2] - obs[5]))"),
    "stride_phase_abs": _snippet("return float(np.abs(obs[2] - obs[5]))"),
    "joint_rhythm_exp": _snippet("right_rhy = float(np.sum(obs[11:14]))",
                                 "left_rhy = float(np.sum(obs[14:17]))",
                                 "return float(np.exp(-np.square(right_rhy + left_rhy)))"),
    "joint_smooth_exp": _snippet("jv = float(np.sum(np.square(obs[11:17])))",
                                 "return float(np.exp(-0.1 * jv))"),
}

SYSTEM_PROMPT = (
    "You design auxiliary reward components for reinforcement learning on MuJoCo "
    "robots. You ground every component in the supplied evidence, follow the code "
    "contract exactly, and answer with strict JSON only."
)

REPAIR_TEMPLATE = """

FEEDBACK ON YOUR PREVIOUS ANSWER
{problem}
Accepted components (keep them; do not reuse their names or measure the same
quantities again):
{accepted}
Rejected components and the reason for each:
{rejected}

Write exactly {n} NEW components that obey every rule above and cover behavioural
differences the accepted components do not. Return one JSON object
{{"components": [...]}} with exactly {n} entries and nothing else.
"""


class EmitError(RuntimeError):
    """Misconfiguration or malformed inputs; the run must not start."""


# --------------------------------------------------------------------------- #
# Evidence: parents, frames, recorded states
# --------------------------------------------------------------------------- #
@dataclass
class Parent:
    pid: str                 # neutral id shown to the model (P1, P2, ...)
    gene_id: str             # never shown to the model
    role: str                # "top" | "bottom"
    capture_dir: str
    telemetry: dict
    frames: list             # selected frames: {episode, step, file, path}
    fitness: float | None = None
    capture_return: float | None = None

    @property
    def score_label(self) -> str:
        if self.fitness is not None:
            return f"eval return {self.fitness:.0f}"
        if self.capture_return is not None:
            return f"capture return {self.capture_return:.0f}"
        return "return unknown"


@dataclass
class States:
    obs: np.ndarray          # (N, obs_dim) float32
    infos: list              # N info dicts
    parent: list             # N parent ids ("" for synthetic states)
    synthetic: bool
    source: str


@dataclass
class Evidence:
    env_id: str
    spec: dict
    parents: list
    states: States
    template: str
    telemetry_text: str
    ranges_text: str
    leg_colors: dict | None = None
    hand_norms: dict = field(default_factory=dict)
    legacy_norms: dict = field(default_factory=dict)


def _is_number(value) -> bool:
    return isinstance(value, (bool, int, float)) and math.isfinite(float(value))


def select_frames(frames: Sequence[dict], max_frames: int) -> list:
    """At most ``max_frames`` frames, the budget split evenly across episodes.

    Within an episode the subset has a uniform stride (so a label can say
    "every N steps") and is END-aligned, so a clip that ends in a fall keeps
    the fall. ``frames`` must be sorted by (episode, step).
    """
    if len(frames) <= max_frames:
        return list(frames)
    by_episode: dict = {}
    for f in frames:
        by_episode.setdefault(f["episode"], []).append(f)
    episodes = sorted(by_episode)[:max_frames]
    base, extra = divmod(max_frames, len(episodes))
    out = []
    for j, ep in enumerate(episodes):
        fs, quota = by_episode[ep], base + (1 if j < extra else 0)
        if len(fs) <= quota:
            out.extend(fs)
            continue
        stride = len(fs) // quota
        out.extend(fs[len(fs) - 1 - stride * i] for i in reversed(range(quota)))
    return out


def common_leg_colors(parents: Sequence[Parent]) -> dict | None:
    """The capture's leg recolouring ({colour: limb}), identical for all parents.

    Mixed recolouring would make the top and bottom groups look different for
    a reason that has nothing to do with behaviour, so it is an error.
    """
    seen = {json.dumps(p.telemetry.get("leg_colors"), sort_keys=True) for p in parents}
    if len(seen) > 1:
        raise EmitError(f"parents were captured with different leg colours: {sorted(seen)}")
    return parents[0].telemetry.get("leg_colors") if parents else None


def load_parents(capture_root: str, top_ids: Sequence[str], bottom_ids: Sequence[str],
                 env_id: str, fitness_map: dict | None, max_frames: int,
                 need_frames: bool) -> list:
    ids = list(top_ids) + list(bottom_ids)
    if len(set(ids)) != len(ids):
        raise EmitError(f"gene ids repeat across --top-gene-ids/--bottom-gene-ids: {ids}")
    parents = []
    for i, gene_id in enumerate(ids):
        role = "top" if i < len(top_ids) else "bottom"
        capture_dir = os.path.join(capture_root, gene_id)
        tel_path = os.path.join(capture_dir, "telemetry.json")
        if not os.path.isfile(tel_path):
            raise EmitError(f"no capture for {gene_id}: {tel_path} missing")
        with open(tel_path, encoding="utf-8") as fh:
            telemetry = json.load(fh)
        tel_env = telemetry.get("env")
        if tel_env and tel_env != env_id:
            raise EmitError(f"{gene_id} was captured on {tel_env}, not {env_id}")
        frames = []
        for entry in telemetry.get("frames") or []:
            if "file" not in entry or "step" not in entry:
                raise EmitError(f"{tel_path}: frame entry without file/step: {entry}")
            frames.append({"episode": int(entry.get("episode", 0)), "step": int(entry["step"]),
                           "file": entry["file"], "path": os.path.join(capture_dir, entry["file"])})
        frames.sort(key=lambda f: (f["episode"], f["step"]))
        frames = select_frames(frames, max_frames)
        if need_frames:
            if not frames:
                raise EmitError(f"{gene_id} has no frames but an image mode was requested")
            missing = [f["path"] for f in frames if not os.path.isfile(f["path"])]
            if missing:
                raise EmitError(f"{gene_id}: frame files missing, e.g. {missing[0]}")
        returns = [float(ep["return"]) for ep in telemetry.get("episodes") or []
                   if isinstance(ep, dict) and _is_number(ep.get("return"))]
        fitness = None
        if fitness_map is not None:
            if gene_id not in fitness_map:
                raise EmitError(f"--fitness-map has no entry for {gene_id}")
            if isinstance(fitness_map[gene_id], bool) or not _is_number(fitness_map[gene_id]):
                raise EmitError(f"--fitness-map value for {gene_id} is not a number")
            fitness = float(fitness_map[gene_id])
        parents.append(Parent(
            pid=f"P{i + 1}", gene_id=gene_id, role=role, capture_dir=capture_dir,
            telemetry=telemetry, frames=frames, fitness=fitness,
            capture_return=float(np.mean(returns)) if returns else None))
    return parents


def load_states(parents: Sequence[Parent], spec: dict,
                max_states: int = MAX_VALIDATION_STATES) -> States:
    """Up to ``max_states`` recorded states, split evenly across parents.

    A present but malformed states.npz is an error: silently falling back to
    synthetic states would weaken the check without anyone noticing.
    """
    per_parent = []
    for p in parents:
        path = os.path.join(p.capture_dir, "states.npz")
        if not os.path.isfile(path):
            continue
        with np.load(path, allow_pickle=False) as data:
            if "obs" not in data.files:
                raise EmitError(f"{path} has no 'obs' array")
            obs = np.asarray(data["obs"], dtype=np.float32)
            if obs.ndim != 2 or obs.shape[1] != spec["obs_dim"]:
                raise EmitError(f"{path}: obs shape {obs.shape}, expected (N, {spec['obs_dim']})")
            n = obs.shape[0]
            cols = {}
            for key in data.files:
                arr = np.asarray(data[key])
                if (key not in ("obs", "episode", "step") and arr.ndim == 1 and len(arr) == n
                        and np.issubdtype(arr.dtype, np.number)):
                    cols[key] = arr.astype(float)
        for key in spec["info_keys"]:
            if key not in cols:
                raise EmitError(f"{path} lacks the {key!r} array that components may read")
        if n:
            per_parent.append((p.pid, obs, cols))
    if not per_parent:
        return synthetic_states(spec, max_states)
    obs_rows, infos, owners = [], [], []
    base, extra = divmod(max_states, len(per_parent))
    for j, (pid, obs, cols) in enumerate(per_parent):
        quota = base + (1 if j < extra else 0)
        idx = np.unique(np.round(np.linspace(0, len(obs) - 1, min(quota, len(obs)))).astype(int))
        obs_rows.append(obs[idx])
        for i in idx:
            infos.append({k: float(v[i]) for k, v in cols.items()})
            owners.append(pid)
    used = len(per_parent)
    return States(np.concatenate(obs_rows), infos, owners, False,
                  f"recorded states.npz from {used}/{len(parents)} parents")


def synthetic_states(spec: dict, n: int = MAX_VALIDATION_STATES) -> States:
    syn = _SYNTHETIC[spec["robot"]]
    rng = np.random.default_rng(0)
    obs = (np.asarray(syn["mean"]) + np.asarray(syn["std"])
           * rng.standard_normal((n, spec["obs_dim"]))).astype(np.float32)
    for i, (lo, hi) in syn["clip"].items():
        obs[:, i] = np.clip(obs[:, i], lo, hi)
    xpos = rng.uniform(*syn["x_position"], size=n)
    infos = [{"x_position": float(xpos[i]), "x_velocity": float(obs[i, 8])} for i in range(n)]
    return States(obs, infos, [""] * n, True, "synthetic (no states.npz found)")


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
_TELEMETRY_ORDER = ("return", "steps", "terminated", "termination_step", "distance",
                    "mean_torso_z", "final_torso_z", "mean_pitch", "final_pitch",
                    "mean_control_cost")
_TELEMETRY_SKIP = frozenset({"index", "seed", "episode", "dt"})


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{value:.4g}"


#: MuJoCo foot geom -> the limb name the prompt uses (obs layout wording).
FOOT_LABELS = {"foot_geom": "right_foot", "foot_left_geom": "left_foot",
               "bfoot": "back_foot", "ffoot": "front_foot"}
TELEMETRY_LEGEND = ("  (return: plain env return; distance: forward travel in m; torso_z in m and "
                    "pitch in rad;\n   foot_contact_<foot>: fraction of steps that foot touches "
                    "the ground)")


def _telemetry_key(key: str, foot_names: Sequence) -> str:
    """foot_contact_<i> -> foot_contact_<foot>, so the model knows which foot."""
    if key.startswith("foot_contact_") and key[13:].isdigit():
        i = int(key[13:])
        if i < len(foot_names) and isinstance(foot_names[i], str):
            return "foot_contact_" + FOOT_LABELS.get(foot_names[i], foot_names[i])
    return key


def render_telemetry(parents: Sequence[Parent]) -> str:
    """Numbers only: strings in telemetry (paths, run dirs) could leak gene ids."""
    blocks = []
    for p in parents:
        lines = [f"{p.pid} ({p.role} group, {p.score_label}):"]
        episodes = [ep for ep in p.telemetry.get("episodes") or [] if isinstance(ep, dict)]
        for j, ep in enumerate(episodes):
            keys = [k for k in _TELEMETRY_ORDER if k in ep]
            keys += sorted(k for k in ep if k.startswith("foot_contact_") and k not in keys)
            keys += sorted(k for k in ep if k not in keys and k not in _TELEMETRY_SKIP)
            feet = ep.get("foot_geom_names") or []
            fields = [f"{_telemetry_key(k, feet)}={_fmt(ep[k])}" for k in keys if _is_number(ep[k])]
            index = ep.get("index") if isinstance(ep.get("index"), int) else j
            lines.append(f"  episode {index}: " + ", ".join(fields))
        if not episodes:
            lines.append("  (no telemetry recorded)")
        blocks.append("\n".join(lines))
    return "\n".join([TELEMETRY_LEGEND] + blocks)


def render_state_ranges(states: States, spec: dict) -> str:
    if states.synthetic:
        return "  (no recorded states are available for this request)"
    q = np.percentile(states.obs.astype(float), [5, 50, 95], axis=0)
    lines = [f"  {'obs[%d]' % i:<12}{q[0, i]:>11.3g}{q[1, i]:>11.3g}{q[2, i]:>11.3g}"
             for i in range(states.obs.shape[1])]
    for key in spec["info_keys"]:
        vals = np.percentile([info[key] for info in states.infos], [5, 50, 95])
        lines.append(f"  {key:<12}{vals[0]:>11.3g}{vals[1]:>11.3g}{vals[2]:>11.3g}")
    return "\n".join(lines)


def render_info_rule(spec: dict) -> str:
    keys = spec["info_keys"]
    if not keys:
        return ("info: do not read it. This environment provides no info entries when an\n"
                "episode starts, so a component must read obs only; a component that reads\n"
                "info is discarded.")
    lines = ["info: only these entries may be read, written as info['<key>'] with single",
             "quotes (they exist both when an episode starts and after every step):"]
    lines += [f"  info['{k}']  {INFO_KEY_DOC[k]}" for k in keys]
    lines.append("Any other use of info is discarded.")
    return "\n".join(lines)


def _frame_runs(frames: Sequence[dict]) -> list:
    """Split frames into runs of one episode with a constant step stride."""
    runs: list = []
    for f in frames:
        if runs:
            run = runs[-1]
            stride = f["step"] - run[-1]["step"]
            if (f["episode"] == run[-1]["episode"] and stride > 0
                    and (len(run) == 1 or stride == run[-1]["step"] - run[-2]["step"])):
                run.append(f)
                continue
        runs.append([f])
    return runs


def render_image_labels(parents: Sequence[Parent]) -> list:
    lines, index = [], 1
    for p in parents:
        for run in _frame_runs(p.frames):
            last = index + len(run) - 1
            head = f"Image {index}" if last == index else f"Images {index}-{last}"
            if len(run) == 1:
                steps = f"env step {run[0]['step']}"
            else:
                stride = run[1]["step"] - run[0]["step"]
                every = "every step" if stride == 1 else f"every {stride} steps"
                steps = f"env steps {run[0]['step']}-{run[-1]['step']}, {every}"
            lines.append(f"  {head}: parent {p.pid} ({p.role} group, {p.score_label}), "
                         f"episode {run[0]['episode']}, {steps}")
            index = last + 1
    return lines


def render_video_labels(parents: Sequence[Parent]) -> list:
    """One label line per parent's clip, describing the visual slots.

    "  Video 1: parent P1 (top group, eval return 6931), 16 frames, env steps
    400-520 every 8 steps"; a clip that spans several runs (episodes or
    strides) lists each run with its episode.
    """
    labels = []
    for k, p in enumerate(parents, 1):
        runs = _frame_runs(p.frames)
        parts = []
        for run in runs:
            if len(run) == 1:
                steps = f"env step {run[0]['step']}"
            else:
                stride = run[1]["step"] - run[0]["step"]
                every = "every step" if stride == 1 else f"every {stride} steps"
                steps = f"env steps {run[0]['step']}-{run[-1]['step']} {every}"
            parts.append(steps if len(runs) == 1 else f"episode {run[0]['episode']} {steps}")
        n = len(p.frames)
        labels.append(f"  Video {k}: parent {p.pid} ({p.role} group, {p.score_label}), "
                      f"{n} frame{'' if n == 1 else 's'}, " + "; ".join(parts))
    return labels


#: Stands in for <<IMAGES>> until the text is split where the videos go.
_VISUAL_SLOT = "\x00visual-evidence\x00"


def build_prompt_segments(ev: Evidence, mode: str, n_components: int,
                          input_format: str = "images") -> list:
    """User text for one mode, split where the videos go.

    Image format, and text mode in either format: one segment (images, if
    any, follow the whole text). Video format, visual modes: one segment more
    than there are parents; video k goes between segments k-1 and k, right
    after the line with its label. visual/blank/shuffled get identical
    segments for a given input format; joined, they are the recorded prompt.
    """
    if input_format not in INPUT_FORMATS:
        raise EmitError(f"unknown input format {input_format!r}")
    video = input_format == "video"
    tail_segments: list = []
    if mode == "text":
        head, noun = ("VIDEOS", "videos") if video else ("IMAGES", "images")
        visual = (f"{head}\nNo {noun} are available for this request: the rendered frames are\n"
                  "withheld. Rely on the telemetry and the recorded state values.")
        evidence_rule = ('the word "telemetry", then which parents and which telemetry\n'
                         "          values motivated the component.")
    else:
        colours = ""
        if ev.leg_colors:
            colours = ("The legs are painted so they can be told apart: "
                       + ", ".join(f"{c} = {limb}" for c, limb in sorted(ev.leg_colors.items()))
                       + ".\n")
        if video:
            labels = render_video_labels(ev.parents)
            if not labels:
                raise EmitError("the video format needs at least one parent")
            visual = (f"VIDEOS\nYou are given {len(labels)} videos, one per parent, each placed "
                      "right after its label below.\nThey are rendered clips of the rollouts; "
                      "the frames of each video are in temporal order.\n"
                      + colours + labels[0] + "\n")
            tail_segments = ["\n" + label + "\n" for label in labels[1:]]
            evidence_rule = ("which parents and video numbers show the difference this\n"
                             "          component targets (what the top group does and the bottom\n"
                             "          group does not).")
        else:
            labels = render_image_labels(ev.parents)
            visual = (f"IMAGES\nYou are given {sum(len(p.frames) for p in ev.parents)} images, "
                      "attached after this text in exactly this order.\nThey are rendered frames "
                      "of the rollouts; the frames of each parent are in temporal order.\n"
                      + colours + "\n".join(labels))
            evidence_rule = ("which parents and image numbers show the difference this\n"
                             "          component targets (what the top group does and the bottom\n"
                             "          group does not).")
    text = ev.template
    for key, value in (("<<INFO>>", render_info_rule(ev.spec)),
                       ("<<STATE_RANGES>>", ev.ranges_text),
                       ("<<IMAGES>>", _VISUAL_SLOT),
                       ("<<TELEMETRY>>", ev.telemetry_text),
                       ("<<EVIDENCE_RULE>>", evidence_rule),
                       ("<<N_COMPONENTS>>", str(n_components))):
        text = text.replace(key, value)
    leftover = re.findall(r"<<[A-Z_]+>>", text)
    if leftover:
        raise EmitError(f"template has unfilled placeholders {sorted(set(leftover))}")
    if text.count(_VISUAL_SLOT) != 1:
        raise EmitError("the template must contain <<IMAGES>> exactly once")
    before, after = text.split(_VISUAL_SLOT)
    if not (video and mode != "text"):
        return [before + visual + after]
    return [before + visual] + tail_segments + [after]


def build_prompt(ev: Evidence, mode: str, n_components: int, input_format: str = "images") -> str:
    """User text for one mode. visual/blank/shuffled get identical text."""
    return "".join(build_prompt_segments(ev, mode, n_components, input_format))


def load_template(robot: str) -> str:
    path = os.path.join(TEMPLATE_DIR, f"library_{robot}.txt")
    if not os.path.isfile(path):
        raise EmitError(f"no library prompt template for {robot}: {path}")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def prompt_hash(user_text: str) -> str:
    return hashlib.sha256((SYSTEM_PROMPT + "\n\n" + user_text).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Images per mode
# --------------------------------------------------------------------------- #
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def png_size(path: str) -> tuple:
    with open(path, "rb") as fh:
        head = fh.read(24)
    if len(head) < 24 or head[:8] != _PNG_SIG or head[12:16] != b"IHDR":
        raise EmitError(f"{path} is not a PNG; blank images and video clips are sized "
                        "from PNG headers")
    return struct.unpack(">II", head[16:24])


def png_bytes(width: int, height: int, rgb=(0, 0, 0)) -> bytes:
    """Solid-colour 8-bit RGB PNG.

    Pure python on purpose: the observer env has pillow, the XQC env has
    imageio, the mock path and tests must import neither, and one writer keeps
    the blank images byte-identical everywhere.
    """
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    raw = (b"\x00" + bytes(rgb) * width) * height
    return (_PNG_SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _blank_frame(out_dir: str, width: int, height: int) -> str:
    # One file per frame size, shared by every blank image (scratch file quota).
    path = os.path.join(out_dir, "blank_frames", f"black_{width}x{height}.png")
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(png_bytes(width, height))
        os.replace(tmp, path)
    return path


def shuffle_order(n: int, seed: int) -> list:
    """Random permutation (never the identity) from a fixed RNG."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()
    while n > 1 and order == list(range(n)):
        order = rng.permutation(n).tolist()
    return order


def plan_images(mode: str, parents: Sequence[Parent], seed: int, out_dir: str) -> tuple:
    """Frame paths to attach and the ground-truth ``image_order`` record.

    Labels always describe the visual slots; for ``shuffled`` the record holds
    what was really shown in each slot plus the slot's label (``slot_*``).
    """
    if mode == "text":
        return [], []
    slots = [(p, f) for p in parents for f in p.frames]
    order = shuffle_order(len(slots), seed) if mode == "shuffled" else list(range(len(slots)))
    paths, image_order = [], []
    for i, j in enumerate(order):
        slot_p, slot_f = slots[i]
        shown_p, shown_f = slots[j]
        if mode == "blank":
            path = _blank_frame(out_dir, *png_size(slot_f["path"]))
            entry = {"image_index": i + 1, "parent": slot_p.pid, "role": slot_p.role,
                     "episode": slot_f["episode"], "step": slot_f["step"],
                     "file": os.path.relpath(path, out_dir), "blank": True}
        else:
            path = shown_f["path"]
            entry = {"image_index": i + 1, "parent": shown_p.pid, "role": shown_p.role,
                     "episode": shown_f["episode"], "step": shown_f["step"], "file": shown_f["file"]}
            if mode == "shuffled":
                entry.update(slot_parent=slot_p.pid, slot_role=slot_p.role,
                             slot_episode=slot_f["episode"], slot_step=slot_f["step"])
        paths.append(path)
        image_order.append(entry)
    return paths, image_order


# --------------------------------------------------------------------------- #
# Videos per mode (video input format)
# --------------------------------------------------------------------------- #
def plan_clips(parents: Sequence[Parent], frames: Sequence[str], labels: Sequence[str]) -> list:
    """Per-parent clips over plan_images' slot-ordered frame paths.

    plan_images orders the slots parent by parent, each parent's frames in
    temporal order, so clip k is the run of slots of parent k: its real frames
    in order (visual), black frames (blank), or whatever the permutation put
    into those slots (shuffled; the label still describes the slots, exactly
    as an image label does). image_order stays the record of what was shown.
    """
    if len(labels) != len(parents):
        raise EmitError(f"{len(labels)} video labels for {len(parents)} parents")
    clips, start = [], 0
    for k, (p, label) in enumerate(zip(parents, labels), 1):
        n = len(p.frames)
        if n < 1:
            raise EmitError(f"parent {p.pid} has no frames for its video")
        clips.append({"video_index": k, "parent": p.pid, "role": p.role, "label": label,
                      "paths": list(frames[start:start + n]),
                      "image_indices": list(range(start + 1, start + n + 1))})
        start += n
    if start != len(frames):
        raise EmitError(f"{len(frames)} planned frames but the parents have {start}")
    return clips


def video_frame_size(parents: Sequence[Parent]) -> tuple:
    """(width, height) that every video frame is brought to.

    The most common size among the parents' frames (ties: the first in slot
    order). It depends only on the parents, so the visual, blank and shuffled
    clips of a run all have one shape.
    """
    sizes = [tuple(png_size(f["path"])) for p in parents for f in p.frames]
    if not sizes:
        raise EmitError("no frames to size the videos from")
    counts = collections.Counter(sizes)
    best = max(counts.values())
    return next(s for s in sizes if counts[s] == best)


def _unfilter_row(kind: int, line: list, prev: list, bpp: int) -> list:
    """PNG filter types 3 (Average) and 4 (Paeth), in place on a list of ints."""
    for x in range(len(line)):
        a = line[x - bpp] if x >= bpp else 0
        b = prev[x]
        if kind == 3:
            line[x] = (line[x] + ((a + b) >> 1)) & 255
        else:
            c = prev[x - bpp] if x >= bpp else 0
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
            line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
    return line


def png_decode(path: str) -> np.ndarray:
    """(H, W, 3) uint8 RGB from an 8-bit non-interlaced PNG, without pillow.

    The mock backend's frame loader (the real video observer uses pillow).
    Gray, gray+alpha, RGB and RGBA are supported; alpha is dropped.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != _PNG_SIG:
        raise EmitError(f"{path} is not a PNG")
    pos, ihdr, idat = 8, None, []
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body[:13])
        elif tag == b"IDAT":
            idat.append(body)
        elif tag == b"IEND":
            break
    if ihdr is None:
        raise EmitError(f"{path}: PNG without IHDR")
    width, height, depth, ctype, _, _, interlace = ihdr
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if depth != 8 or channels is None or interlace:
        raise EmitError(f"{path}: unsupported PNG (bit depth {depth}, colour type {ctype}, "
                        f"interlace {interlace})")
    stride = width * channels
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), dtype=np.uint8)
    if raw.size != height * (stride + 1):
        raise EmitError(f"{path}: truncated PNG data")
    rows = raw.reshape(height, stride + 1)
    out = np.empty((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int64)
    for y in range(height):
        kind, line = int(rows[y, 0]), rows[y, 1:].astype(np.int64)
        if kind == 0:
            cur = line
        elif kind == 1:   # Sub: a running sum per channel, mod 256
            cur = np.cumsum(line.reshape(width, channels), axis=0).reshape(-1) & 255
        elif kind == 2:   # Up
            cur = (line + prev) & 255
        elif kind in (3, 4):
            cur = np.asarray(_unfilter_row(kind, line.tolist(), prev.tolist(), channels),
                             dtype=np.int64)
        else:
            raise EmitError(f"{path}: bad PNG filter type {kind}")
        out[y] = cur
        prev = cur
    img = out.reshape(height, width, channels)
    if channels in (1, 2):
        return np.repeat(img[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(img[:, :, :3])


def resize_nearest(frame: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """Nearest-neighbour resize of (H, W, C) to ``size`` = (width, height)."""
    width, height = int(size[0]), int(size[1])
    h, w = frame.shape[:2]
    if (w, h) == (width, height):
        return frame
    ys = (np.arange(height) * h // height).astype(int)
    xs = (np.arange(width) * w // width).astype(int)
    return frame[ys][:, xs]


def mock_load_frame(path: str, size: Sequence[int]) -> np.ndarray:
    return resize_nearest(png_decode(path), size)


def build_video_request(system_prompt: str, segments: Sequence[str], clips: Sequence[dict],
                        frame_size: Sequence[int] | None, load_frame, *,
                        video_token: str = VIDEO_TOKEN, image_token: str = IMAGE_TOKEN) -> tuple:
    """(messages, videos) for a video-native chat model. Pure: no model, no torch.

    ``messages``: a system turn and one user turn whose content alternates
    text and video items (segment 0, video 1, segment 1, ..., video n,
    segment n), so each video directly follows the text ending with its label.
    ``videos``: one uint8 array (T, H, W, 3) per clip, in the same order, every
    frame loaded with ``load_frame(path, (width, height))``. No clips (text
    mode) gives a single text item and no videos.
    """
    if len(segments) != len(clips) + 1:
        raise EmitError(f"{len(segments)} text segments for {len(clips)} videos "
                        "(need one more segment than videos)")
    for seg in segments:
        for token in (video_token, image_token):
            if token and token in seg:
                raise EmitError(f"the prompt text contains the literal token {token!r}")
    for k, clip in enumerate(clips):
        if not segments[k].endswith(clip["label"] + "\n"):
            raise EmitError(f"video {k + 1} would not follow its label {clip['label'].strip()!r}")
    content = []
    for k, seg in enumerate(segments):
        if seg:
            content.append({"type": "text", "text": seg})
        if k < len(clips):
            content.append({"type": "video"})
    messages = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": content}]
    videos = []
    if clips:
        if frame_size is None:
            raise EmitError("videos need a frame size")
        width, height = int(frame_size[0]), int(frame_size[1])
        for clip in clips:
            frames = [np.asarray(load_frame(path, (width, height))) for path in clip["paths"]]
            bad = [(f.shape, str(f.dtype)) for f in frames
                   if f.shape != (height, width, 3) or f.dtype != np.uint8]
            if not frames or bad:
                raise EmitError(f"video {clip['video_index']}: frames must be uint8 "
                                f"({height}, {width}, 3), got {bad[:2] or 'no frames'}")
            videos.append(np.stack(frames))
    return messages, videos


def render_video_chat(messages: Sequence[dict], video_token: str = VIDEO_TOKEN,
                      image_token: str = IMAGE_TOKEN) -> str:
    """What VIDEO_CHAT_TEMPLATE renders, in plain python (the expected prompt)."""
    out = []
    for message in messages:
        role = message["role"]
        if role == "system":
            out.append("<<SYS>>\n" + message["content"][0]["text"] + "\n<</SYS>>\n\n")
        elif role == "user":
            out.append("[INST] ")
            for item in message["content"]:
                kind = item["type"]
                if kind == "text":
                    out.append(item["text"])
                elif kind == "video":
                    out.append(video_token)
                elif kind == "image":
                    out.append(image_token)
                else:
                    raise EmitError(f"unknown content type {kind!r}")
            out.append(" [/INST]")
        elif role == "assistant":
            out.append(" " + message["content"][0]["text"] + "</s> ")
        else:
            raise EmitError(f"unsupported role {role!r}")
    return "".join(out)


def check_video_prompt(prompt: str, labels: Sequence[str], video_token: str = VIDEO_TOKEN,
                       image_token: str | None = IMAGE_TOKEN) -> None:
    """Raise unless ``prompt`` has one video token per label, each right after its label line, and no image token."""
    parts = prompt.split(video_token)
    if len(parts) != len(labels) + 1:
        raise EmitError(f"the rendered prompt has {len(parts) - 1} {video_token} tokens "
                        f"for {len(labels)} videos")
    if image_token and image_token in prompt:
        raise EmitError(f"the rendered prompt contains {image_token}")
    for k, label in enumerate(labels):
        if not parts[k].endswith(label + "\n"):
            raise EmitError(f"video {k + 1} is not right after its label {label.strip()!r}")


def plm_messages(messages: Sequence[dict]) -> list:
    """build_video_request's messages in the Perception-LM layout.

    The system content becomes a plain string; the user turn becomes its video
    item (at most one) followed by ONE text item, the user's text segments
    joined unchanged. The template would trim and concatenate them anyway; one
    item keeps the join explicit.
    """
    if len(messages) != 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
        raise EmitError("expected a system turn and one user turn")
    items = messages[1]["content"]
    videos = [item for item in items if item["type"] == "video"]
    if len(videos) > 1:
        raise EmitError(f"{len(videos)} videos in one request: the Perception-LM chat template puts "
                        "every video before all text, so a clip could not follow its label; "
                        "send one clip per request")
    unknown = sorted({item["type"] for item in items} - {"text", "video"})
    if unknown:
        raise EmitError(f"unsupported content types {unknown}")
    text = "".join(item["text"] for item in items if item["type"] == "text")
    return [{"role": "system", "content": messages[0]["content"][0]["text"]},
            {"role": "user", "content": [dict(v) for v in videos] + [{"type": "text", "text": text}]}]


def render_plm_chat(messages: Sequence[dict], bos_token: str, video_token: str = PLM_VIDEO_TOKEN,
                    image_token: str = PLM_IMAGE_TOKEN, add_generation_prompt: bool = True) -> str:
    """What PLM_CHAT_TEMPLATE renders, in plain python (the expected prompt)."""
    msgs = list(messages)
    system = PLM_DEFAULT_SYSTEM
    if msgs and msgs[0]["role"] == "system":
        if not isinstance(msgs[0]["content"], str):
            raise EmitError("the Perception-LM system content must be a string")
        system = msgs[0]["content"].strip()
        msgs = msgs[1:]
    out = [bos_token, "<|start_header_id|>system<|end_header_id|>\n\n", system, "<|eot_id|>"]
    for message in msgs:
        items = message["content"]
        unknown = sorted({item["type"] for item in items} - {"text", "video", "image"})
        if unknown:
            raise EmitError(f"unsupported content types {unknown}")
        out.append("<|start_header_id|>" + message["role"] + "<|end_header_id|>\n\n")
        out += [image_token for item in items if item["type"] == "image"]
        out += [video_token for item in items if item["type"] == "video"]
        out += [item["text"].strip() for item in items if item["type"] == "text"]
        out.append("<|eot_id|>")
    if add_generation_prompt:
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def check_plm_prompt(prompt: str, n_videos: int, video_token: str = PLM_VIDEO_TOKEN,
                     image_token: str | None = PLM_IMAGE_TOKEN) -> None:
    """Raise unless the user turn of ``prompt`` opens with exactly ``n_videos`` video tokens and nothing else is visual."""
    if prompt.count(video_token) != n_videos:
        raise EmitError(f"the rendered prompt has {prompt.count(video_token)} {video_token} tokens "
                        f"for {n_videos} videos")
    if image_token and image_token in prompt:
        raise EmitError(f"the rendered prompt contains {image_token}")
    header = "<|start_header_id|>user<|end_header_id|>\n\n"
    if prompt.count(header) != 1:
        raise EmitError(f"expected one user turn, got {prompt.count(header)}")
    if n_videos and not prompt.split(header, 1)[1].startswith(video_token * n_videos):
        raise EmitError("the video does not open the user turn")


def video_token_runs(ids: Sequence[int], video_token_id: int) -> list:
    """Lengths of the contiguous runs of ``video_token_id`` in a token id sequence."""
    runs, n = [], 0
    for t in ids:
        if t == video_token_id:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return runs


def check_video_token_runs(runs: Sequence[int], frames_per_clip: Sequence[int]) -> int | None:
    """Tokens per frame; raises unless there is one run per clip, proportional to its frames.

    Catches a template or processor that dropped, merged or reordered videos,
    and processors that expand every video with the first clip's length.
    """
    if len(runs) != len(frames_per_clip):
        raise EmitError(f"the tokenized prompt has {len(runs)} runs of video tokens for "
                        f"{len(frames_per_clip)} videos (runs {list(runs)})")
    if not runs:
        return None
    if any(t < 1 or r % t for r, t in zip(runs, frames_per_clip)):
        raise EmitError(f"video token runs {list(runs)} are not multiples of the frame counts "
                        f"{list(frames_per_clip)}")
    per_frame = {r // t for r, t in zip(runs, frames_per_clip)}
    if len(per_frame) != 1:
        raise EmitError(f"video token runs {list(runs)} give different tokens per frame for "
                        f"frame counts {list(frames_per_clip)}")
    return per_frame.pop()


# --------------------------------------------------------------------------- #
# Parsing, normalisation, validation
# --------------------------------------------------------------------------- #
_CODE_FENCE_RE = re.compile(r"^```(?:python)?\s*|\s*```$", re.MULTILINE)


def parse_components(text: str) -> list:
    """The component list from a model response (fences and prose tolerated).

    ``strict=False`` accepts raw newlines inside JSON strings, which is how
    Gemma usually writes multi-line code.
    """
    if not text or not text.strip():
        raise ValueError("empty response")
    cleaned = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")
    decoder = json.JSONDecoder(strict=False)
    try:  # raw_decode: trailing prose after the object is ignored
        obj, _ = decoder.raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        # Models sometimes escape a single quote inside a JSON string (\'), which
        # is never valid JSON but is unambiguous; one retry with it unescaped
        # saves the sample instead of losing all of its components.
        repaired = cleaned[start:].replace("\\'", "'")
        if repaired == cleaned[start:]:
            raise ValueError(f"invalid JSON: {exc}") from exc
        try:
            obj, _ = decoder.raw_decode(repaired)
        except json.JSONDecodeError:
            raise ValueError(f"invalid JSON: {exc}") from exc
    comps = obj.get("components") if isinstance(obj, dict) else None
    if not isinstance(comps, list):
        raise ValueError('JSON object has no "components" list')
    return comps


def clean_name(raw) -> str | None:
    """Lower-case snake_case; ``None`` if nothing valid is left."""
    if not isinstance(raw, str):
        return None
    name = re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower())).strip("_")
    name = name[:32].rstrip("_")
    return name if NAME_RE.match(name) else None


def clean_code(code: str) -> str:
    """Strip markdown fences; undo a doubly escaped JSON string (literal "\\n")."""
    text = _CODE_FENCE_RE.sub("", code).strip()
    if "\n" not in text and "\\n" in text:
        text = text.replace("\\n", "\n")
    return text + "\n"


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


class _Canon(ast.NodeTransformer):
    """Spelling-insensitive form: float() casts dropped, square/power -> **, ints -> floats."""

    def visit_Call(self, node):
        self.generic_visit(node)
        name = _dotted(node.func)
        if name in ("float", "np.float32", "np.float64") and len(node.args) == 1 and not node.keywords:
            return node.args[0]
        if name == "np.square" and len(node.args) == 1:
            return ast.BinOp(node.args[0], ast.Pow(), ast.Constant(2.0))
        if name == "np.power" and len(node.args) == 2:
            return ast.BinOp(node.args[0], ast.Pow(), node.args[1])
        if name == "abs":
            node.func = ast.Attribute(ast.Name("np", ast.Load()), "abs", ast.Load())
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return ast.Constant(float(node.value))
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.UAdd):
            return node.operand
        if (isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, float)):
            return ast.Constant(-node.operand.value)
        return node


class _Inline(ast.NodeTransformer):
    def __init__(self, env):
        self.env = env

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.env:
            return copy.deepcopy(self.env[node.id])
        return node


class _RenameLocals(ast.NodeTransformer):
    _KEEP = frozenset({"obs", "action", "info", "np", "abs", "float", "int", "len",
                       "min", "max", "range", "sum"})

    def __init__(self):
        self.names = {}

    def visit_Name(self, node):
        if node.id in self._KEEP:
            return node
        new = self.names.setdefault(node.id, f"v{len(self.names)}")
        return ast.Name(new, node.ctx)


def normalize_code(code: str) -> str | None:
    """AST fingerprint for de-duplication and copy flags.

    Straight-line bodies (assignments then return) are inlined into one
    expression, so naming intermediate variables does not hide a copy; other
    bodies get canonical local names. Comments, whitespace, quotes, float()
    casts, ``np.square(x)`` vs ``x ** 2`` and ``4`` vs ``4.0`` do not matter.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    body = list(fns[0].body)
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]
    straight = (body and isinstance(body[-1], ast.Return) and body[-1].value is not None
                and all(isinstance(s, ast.Assign) and len(s.targets) == 1
                        and isinstance(s.targets[0], ast.Name) for s in body[:-1]))
    if straight:
        env: dict = {}
        for stmt in body[:-1]:
            env[stmt.targets[0].id] = _Inline(env).visit(copy.deepcopy(stmt.value))
        node = _Inline(env).visit(copy.deepcopy(body[-1].value))
    else:
        node = _RenameLocals().visit(ast.Module(body=copy.deepcopy(body), type_ignores=[]))
    return ast.dump(_Canon().visit(node))


def _norm_index(named_codes: dict) -> dict:
    index: dict = {}
    for label, code in named_codes.items():
        norm = normalize_code(code)
        if norm is None:
            raise EmitError(f"reference component {label} does not parse")
        index.setdefault(norm, []).append(label)
    return index


def hand_library_norms() -> dict:
    codes = {}
    for path in HAND_LIBRARY_PATHS:
        if not os.path.isfile(path):
            raise EmitError(f"hand library missing (needed for copy flags): {path}")
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        stem = os.path.splitext(os.path.basename(path))[0]
        for comp in payload.get("components", []):
            codes[f"{stem}:{comp['name']}"] = comp["code"]
    return _norm_index(codes)


def static_problem(code: str, spec: dict) -> str | None:
    """Reason a snippet can never be a PBRS potential for this env, or None."""
    ok, reason = _sandbox.validate_aux_reward_code(code)
    if not ok:
        return f"sandbox: {reason}"
    tree = ast.parse(code)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    allowed = spec["info_keys"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                elts = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
                if not all(isinstance(e, ast.Name) for e in elts):
                    return "assigns into obs/info or another subscript; only local names may be assigned"
        if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
            continue
        if node.id == "action":
            return "reads action; a PBRS potential must depend on the state only (obs, info)"
        if node.id == "info":
            sub = parents.get(node)
            key = sub.slice if isinstance(sub, ast.Subscript) and sub.value is node else None
            key = key.value if isinstance(key, ast.Constant) else None
            if not allowed:
                return "reads info; this environment has no info entries at reset, read obs only"
            if key not in allowed:
                return (f"reads info other than {', '.join(repr(k) for k in allowed)} "
                        "(the only info available at both reset and step)")
    return None


class _Timeout(Exception):
    pass


def _on_alarm(_signum, _frame):
    raise _Timeout()


def runtime_stats(code: str, states: States, act_dim: int,
                  budget_sec: float | None = None) -> dict:
    """Run a statically valid component on every validation state.

    The whole pass shares one SIGALRM budget (default 2.5 ms per state, at
    least 2 s): the sandbox allows ``range`` and ``sum``, so a snippet can
    still be pathologically slow, and training gives all components of one
    step only 50 ms together.
    """
    fn = _sandbox.load_aux_reward(code)
    n = len(states.infos)
    budget = budget_sec if budget_sec is not None else max(2.0, 0.0025 * n)
    values = np.full(n, np.nan)
    action = np.zeros(act_dim, dtype=np.float32)
    timed_out = False
    old = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, budget)
        try:
            with np.errstate(all="ignore"):
                for i in range(n):
                    try:
                        values[i] = float(fn(states.obs[i].copy(), action, dict(states.infos[i])))
                    except _Timeout:
                        raise
                    except Exception:  # pylint: disable=broad-except
                        pass  # counted as a failure (NaN)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except _Timeout:
        timed_out = True
    finally:
        signal.signal(signal.SIGALRM, old)
    finite = np.isfinite(values)
    v = values[finite]
    stats = {
        "mean": float(v.mean()) if v.size else None,
        "std": float(v.std()) if v.size else None,
        "min": float(v.min()) if v.size else None,
        "max": float(v.max()) if v.size else None,
        "frac_outside_unit": (float(np.mean((v < -UNIT_TOL) | (v > 1.0 + UNIT_TOL)))
                              if v.size else None),
        "fail_rate": float(1.0 - finite.mean()) if n else 1.0,
        "n_states": n,
        "synthetic": states.synthetic,
    }
    if timed_out:
        stats["timed_out"] = True
    if not states.synthetic:
        owners = np.asarray(states.parent)
        stats["parent_means"] = {
            pid: (float(values[(owners == pid) & finite].mean())
                  if np.any((owners == pid) & finite) else None)
            for pid in dict.fromkeys(states.parent)}
    return stats


def stats_problems(stats: dict) -> list:
    problems = []
    if stats.get("timed_out"):
        problems.append("too slow: ran out of the time budget on the validation states")
    if stats["fail_rate"] > MAX_FAIL_RATE:
        problems.append(f"raises or returns NaN/inf on {100 * stats['fail_rate']:.1f}% of "
                        f"recorded states (max {100 * MAX_FAIL_RATE:.0f}%)")
    elif stats["std"] is not None and stats["std"] < MIN_STD:
        problems.append(f"constant on the recorded states (std {stats['std']:.2g})")
    if stats["frac_outside_unit"] is not None and stats["frac_outside_unit"] > MAX_OUTSIDE_UNIT:
        problems.append(f"{100 * stats['frac_outside_unit']:.1f}% of values outside [0, 1] "
                        f"(max {100 * MAX_OUTSIDE_UNIT:.0f}%); observed range "
                        f"[{stats['min']:.3g}, {stats['max']:.3g}]")
    return problems


def _text_field(value, limit: int = 500) -> str:
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    return str(value or "").strip()[:limit]


def screen_components(items: Sequence, *, ev: Evidence, n_target: int, attempt: int,
                      accepted: list, rejected: list, norms: dict) -> None:
    """Validate raw model components, appending to ``accepted``/``rejected``.

    ``norms`` maps the fingerprint of every accepted component to its name,
    so duplicates are caught across the repair round too. A validator crash on
    one component (e.g. RecursionError on absurdly nested code) rejects that
    component instead of ending the run.
    """
    for item in items:
        try:
            _screen_one(item, ev=ev, n_target=n_target, attempt=attempt,
                        accepted=accepted, rejected=rejected, norms=norms)
        except Exception as exc:  # pylint: disable=broad-except
            rejected.append({"name": item.get("name") if isinstance(item, dict) else None,
                             "code": None, "attempt": attempt,
                             "reason": f"validator error: {type(exc).__name__}: {exc}"[:500]})


def _screen_one(item, *, ev: Evidence, n_target: int, attempt: int,
                accepted: list, rejected: list, norms: dict) -> None:
    if not isinstance(item, dict):
        rejected.append({"name": None, "code": None, "attempt": attempt,
                         "reason": "component is not a JSON object"})
        return
    raw_name, raw_code = item.get("name"), item.get("code")
    code = clean_code(raw_code) if isinstance(raw_code, str) else None
    shown = code if code is not None else (None if raw_code is None else str(raw_code))
    entry = {"name": raw_name if isinstance(raw_name, str) else None,
             "code": shown[:2000] if shown else shown, "attempt": attempt}
    name = clean_name(raw_name)
    if len(accepted) >= n_target:
        reason = f"beyond the {n_target} requested components"
    elif name is None:
        reason = f"invalid name {raw_name!r}; must be snake_case matching {NAME_RE.pattern}"
    elif not code or not code.strip():
        reason = "code is missing or not a string"
    else:
        reason = static_problem(code, ev.spec)
    norm = None
    if reason is None:
        norm = normalize_code(code)
        if norm in norms:
            reason = f"duplicate: same formula as accepted component {norms[norm]!r}"
    stats = None
    if reason is None:
        stats = runtime_stats(code, ev.states, ev.spec["act_dim"])
        problems = stats_problems(stats)
        if problems:
            reason = "; ".join(problems)
    if reason is not None:
        entry["reason"] = reason
        if stats is not None:
            entry["stats"] = stats
        rejected.append(entry)
        return
    taken = {c["name"] for c in accepted}
    final_name, k = name, 2
    while final_name in taken:
        final_name = f"{name[:32 - len(str(k)) - 1]}_{k}"
        k += 1
    hand = sorted(ev.hand_norms.get(norm, []))
    legacy = sorted(ev.legacy_norms.get(norm, []))
    comp = {
        "name": final_name,
        "description": _text_field(item.get("description")),
        "evidence": _text_field(item.get("evidence")),
        "code": code,
        "stats": stats,
        "flags": {"matches_hand": bool(hand), "matches_legacy_example": bool(legacy),
                  "matched": hand + [f"legacy:{x}" for x in legacy]},
        "attempt": attempt,
    }
    if final_name != raw_name:
        comp["model_name"] = raw_name
    norms[norm] = final_name
    accepted.append(comp)


def repair_request(problem: str, accepted: Sequence[dict], rejected: Sequence[dict], n: int) -> str:
    acc = "\n".join(f"  - {c['name']}: {c['description']}" for c in accepted) or "  (none)"
    rej_lines = []
    for r in rejected:
        rej_lines.append(f"  - {r.get('name')!s}: {r['reason']}")
        if r.get("code"):
            rej_lines.extend("      " + line for line in str(r["code"])[:600].splitlines())
    rej = "\n".join(rej_lines) or "  (none)"
    return REPAIR_TEMPLATE.format(problem=problem, accepted=acc, rejected=rej, n=n)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _sampling_env(temperature: float, top_p: float, seed: int):
    """HFObserver reads its sampling settings from these at generate time."""
    new = {"VLM_OBSERVER_TEMPERATURE": repr(float(temperature)),
           "VLM_OBSERVER_TOP_P": repr(float(top_p)),
           "VLM_OBSERVER_SEED": str(int(seed))}
    old = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def sampling_from_env(environ=None) -> tuple:
    """(generate kwargs, seed) with HFObserver's semantics.

    VLM_OBSERVER_TEMPERATURE (default 0) > 0 samples with that temperature and
    VLM_OBSERVER_TOP_P, seeded from VLM_OBSERVER_SEED when it parses as an
    int; 0 is greedy decoding and seeds nothing.
    """
    env = os.environ if environ is None else environ
    temperature = float(env.get("VLM_OBSERVER_TEMPERATURE", "0") or 0)
    top_p = float(env.get("VLM_OBSERVER_TOP_P", "1.0") or 1.0)
    if temperature <= 0:
        return {"do_sample": False}, None
    try:
        seed = int(env.get("VLM_OBSERVER_SEED"))
    except (TypeError, ValueError):
        seed = None
    return {"do_sample": True, "temperature": temperature, "top_p": top_p}, seed


def _transformers_version(module) -> tuple:
    parts = re.findall(r"\d+", getattr(module, "__version__", "0"))[:2]
    return tuple(int(p) for p in parts) + (0,) * (2 - len(parts))


class HFVideoObserver:
    """A video-native transformers model (LLaVA-NeXT-Video) fed one video per clip.

    Loads AutoProcessor and the class config.architectures names (default
    LlavaNextVideoForConditionalGeneration), with device_map="auto". Every
    call renders the chat with VIDEO_CHAT_TEMPLATE through the processor,
    checks the prompt (one <video> per clip, each right after its label), runs
    ``processor(text=[prompt], videos=[(T, H, W, 3) uint8 per clip],
    return_tensors="pt")``, checks that pixel_values_videos holds every frame
    of every clip and that the tokens hold one run of video tokens per clip,
    proportional to its frames, and generates with
    HFObserver's sampling env vars. Anything unexpected raises; there is no
    fallback to images or text.
    """

    def __init__(self, model_id: str, revision: str, dtype: str = "bfloat16",
                 max_new_tokens: int = 2048):
        import torch
        import transformers
        from transformers import AutoConfig, AutoProcessor

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        config = AutoConfig.from_pretrained(model_id, revision=revision)
        archs = list(getattr(config, "architectures", None) or [])
        class_name = next((a for a in archs if "Video" in a), archs[0] if archs else
                          DEFAULT_VIDEO_MODEL_CLASS)
        model_cls = getattr(transformers, class_name, None)
        if model_cls is None:
            raise RuntimeError(f"transformers {transformers.__version__} has no {class_name} "
                               f"(config.architectures of {model_id}: {archs})")
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        proc_name = type(self.processor).__name__
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.video_token = getattr(self.processor, "video_token", None)
        if (self.tokenizer is None or not self.video_token
                or getattr(self.processor, "video_processor", None) is None):
            raise RuntimeError(f"{proc_name} of {model_id} has no tokenizer / video_token / "
                               "video_processor: not a video processor; use --input-format images")
        if self.video_token == VIDEO_TOKEN:
            self.chat_format = "llava_mistral"
        elif self.video_token == PLM_VIDEO_TOKEN and proc_name == PLM_PROCESSOR_CLASS:
            self.chat_format = "perception_lm"
        else:
            raise RuntimeError(f"{model_id} ({proc_name}) uses video token {self.video_token!r}; "
                               f"supported: {VIDEO_TOKEN!r} (VIDEO_CHAT_TEMPLATE, LLaVA-NeXT-Video) "
                               f"and {PLM_VIDEO_TOKEN!r} ({PLM_PROCESSOR_CLASS})")
        self.video_token_id = self.tokenizer.convert_tokens_to_ids(self.video_token)
        config_id = getattr(config, "video_token_index", getattr(config, "video_token_id", None))
        if (self.video_token_id is None or self.video_token_id == self.tokenizer.unk_token_id
                or (config_id is not None and config_id != self.video_token_id)):
            raise RuntimeError(f"video token {self.video_token!r} has id {self.video_token_id} in "
                               f"the tokenizer but {config_id} in the config of {model_id}")
        self.image_token = getattr(self.processor, "image_token", None) or IMAGE_TOKEN
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)
        if self.image_token_id == self.tokenizer.unk_token_id:
            self.image_token_id = None   # no image token: nothing to check for
        if self.chat_format == "perception_lm":
            shipped_renders_video = self._check_plm_chat_template(model_id)
        else:
            shipped_renders_video = self._check_chat_template(model_id)

        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                       "float32": torch.float32}[dtype]
        # `dtype` replaced `torch_dtype` in transformers 4.56 (still accepted, deprecated).
        dtype_kw = "dtype" if _transformers_version(transformers) >= (4, 56) else "torch_dtype"
        self.model = model_cls.from_pretrained(model_id, revision=revision, device_map="auto",
                                               **{dtype_kw: torch_dtype})
        self.model.eval()
        text_config = getattr(self.model.config, "text_config", self.model.config)
        self.max_positions = getattr(text_config, "max_position_embeddings", None)
        self.last_request_info = None
        self.info = {
            "observer": "aux_library.HFVideoObserver",
            "model_class": class_name, "processor_class": proc_name,
            "transformers_version": transformers.__version__,
            "torch_version": getattr(torch, "__version__", None), "dtype": dtype,
            "video_token": self.video_token, "video_token_id": self.video_token_id,
            "chat_format": self.chat_format,
            "chat_template": ("aux_library.VIDEO_CHAT_TEMPLATE" if self.chat_format == "llava_mistral"
                              else "the checkpoint's own (checked against render_plm_chat)"),
            "shipped_chat_template_renders_video": shipped_renders_video,
            "max_position_embeddings": self.max_positions,
        }
        print(f"[aux_library] video observer: {class_name} + {proc_name}, transformers "
              f"{transformers.__version__}, video token {self.video_token!r} "
              f"(id {self.video_token_id})", flush=True)

    def _render(self, messages: list, chat_template: str | None) -> str:
        kwargs = {"add_generation_prompt": True, "tokenize": False}
        if chat_template is not None:
            kwargs["chat_template"] = chat_template
        prompt = self.processor.apply_chat_template(copy.deepcopy(messages), **kwargs)
        if not isinstance(prompt, str):
            raise RuntimeError(f"apply_chat_template(tokenize=False) returned {type(prompt).__name__}, "
                               "not a string")
        return prompt

    def _check_chat_template(self, model_id: str) -> bool:
        """VIDEO_CHAT_TEMPLATE must frame text exactly like the checkpoint's own template.

        Returns whether the checkpoint's own template renders a video item in
        place (informational; LLaVA-NeXT-Video-7B-32K-hf's drops it).
        """
        probe = [{"role": "system", "content": [{"type": "text", "text": "SYSTEM PROBE"}]},
                 {"role": "user", "content": [{"type": "text", "text": "USER PROBE"}]}]
        try:
            shipped = self._render(probe, None)
        except Exception as exc:  # pylint: disable=broad-except
            raise RuntimeError(f"the chat template of {model_id} fails on a text-only system+user "
                               f"conversation ({type(exc).__name__}: {exc}); cannot check that "
                               "VIDEO_CHAT_TEMPLATE matches its format") from exc
        ours = self._render(probe, VIDEO_CHAT_TEMPLATE)
        if shipped != ours or ours != render_video_chat(probe):
            raise RuntimeError(f"{model_id} frames a conversation as {shipped!r}, but "
                               f"VIDEO_CHAT_TEMPLATE renders {ours!r}: it is written for the "
                               "LLaVA-NeXT-Video-7B-32K (Mistral [INST]) format; add a template "
                               "for this model")
        video_probe = [{"role": "user", "content": [{"type": "text", "text": "BEFORE"},
                                                    {"type": "video"},
                                                    {"type": "text", "text": "AFTER"}]}]
        try:
            rendered = self._render(video_probe, None)
            in_place = (rendered.count(self.video_token) == 1
                        and rendered.index("BEFORE") < rendered.index(self.video_token)
                        < rendered.index("AFTER"))
        except Exception:  # pylint: disable=broad-except
            in_place = False
        if not in_place:
            print(f"[aux_library] the chat template shipped with {model_id} does not render a "
                  "video item in place; using VIDEO_CHAT_TEMPLATE (same format, items in order)",
                  flush=True)
        return in_place

    def _check_plm_chat_template(self, model_id: str) -> bool:
        """The checkpoint's own template must render exactly like render_plm_chat().

        Probes a video between two padded text items (videos first, texts
        trimmed and joined) and a text-only turn. Returns True: the template
        renders a video item, before all text.
        """
        bos = getattr(self.tokenizer, "bos_token", None)
        if not bos:
            raise RuntimeError(f"the tokenizer of {model_id} has no bos_token")
        probes = (
            [{"role": "system", "content": " SYSTEM PROBE\n"},
             {"role": "user", "content": [{"type": "text", "text": "BEFORE\n"}, {"type": "video"},
                                          {"type": "text", "text": "\nAFTER "}]}],
            [{"role": "system", "content": "SYSTEM PROBE"},
             {"role": "user", "content": [{"type": "text", "text": "USER PROBE"}]}],
        )
        for probe in probes:
            try:
                shipped = self._render(probe, None)
            except Exception as exc:  # pylint: disable=broad-except
                raise RuntimeError(f"the chat template of {model_id} fails on {probe!r} "
                                   f"({type(exc).__name__}: {exc})") from exc
            expected = render_plm_chat(probe, bos, self.video_token, self.image_token)
            if shipped != expected:
                raise RuntimeError(f"{model_id} renders {probe!r} as {shipped!r}, but "
                                   f"render_plm_chat() gives {expected!r}: its chat template is not "
                                   "PLM_CHAT_TEMPLATE; update the Perception-LM format")
        return True

    @staticmethod
    def load_frame(path: str, size: Sequence[int]) -> np.ndarray:
        from PIL import Image
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if rgb.size != tuple(size):
                rgb = rgb.resize(tuple(int(s) for s in size), Image.BICUBIC)
            return np.asarray(rgb, dtype=np.uint8)

    def observe(self, system_prompt: str, segments: Sequence[str], clips: Sequence[dict],
                frame_size: Sequence[int] | None) -> str:
        self.last_request_info = None
        messages, videos = build_video_request(system_prompt, segments, clips, frame_size,
                                               self.load_frame, video_token=self.video_token,
                                               image_token=self.image_token)
        kwargs = {"return_tensors": "pt"}
        if self.chat_format == "perception_lm":
            # The checkpoint's template: the clip opens the user turn, then the text.
            messages = plm_messages(messages)
            prompt = self._render(messages, None)
            expected = render_plm_chat(messages, self.tokenizer.bos_token, self.video_token,
                                       self.image_token)
            if prompt != expected:
                raise RuntimeError("the Perception-LM chat template rendered differently from "
                                   "render_plm_chat(); refusing to guess where the video is")
            check_plm_prompt(prompt, len(clips), self.video_token, self.image_token)
            # The template writes the BOS itself (the processor would add a second one),
            # and every frame we send must reach the model (no frame sampling).
            kwargs["add_special_tokens"] = False
            if videos:
                kwargs["do_sample_frames"] = False
        else:
            prompt = self._render(messages, VIDEO_CHAT_TEMPLATE)
            expected = render_video_chat(messages, self.video_token, self.image_token)
            if prompt != expected:
                raise RuntimeError("apply_chat_template rendered VIDEO_CHAT_TEMPLATE differently from "
                                   "render_video_chat(); refusing to guess where the videos are")
            check_video_prompt(prompt, [c["label"] for c in clips], self.video_token,
                               self.image_token)
        kwargs["text"] = [prompt]
        if videos:
            kwargs["videos"] = videos
        inputs = self.processor(**kwargs)
        if videos and "pixel_values_videos" not in inputs:
            raise RuntimeError(f"the processor returned no pixel_values_videos (keys {sorted(inputs)})")
        if not videos and "pixel_values_videos" in inputs:
            raise RuntimeError("the processor returned pixel_values_videos for a request without videos")
        frames_per_clip = [int(v.shape[0]) for v in videos]
        pixel_shape = None
        if videos:
            # (videos, frames, C, H, W): every frame we sent, none sampled away. The
            # token-run check below cannot see this (fewer frames, proportionally fewer tokens).
            pixel_shape = [int(s) for s in inputs["pixel_values_videos"].shape]
            if (len(pixel_shape) != 5 or pixel_shape[0] != len(videos)
                    or any(n != pixel_shape[1] for n in frames_per_clip)):
                raise RuntimeError(f"the processor turned {len(videos)} clips of {frames_per_clip} "
                                   f"frames into pixel_values_videos of shape {pixel_shape}: "
                                   "frames were dropped, sampled or merged")
        ids = [int(t) for t in inputs["input_ids"][0].tolist()]
        bos = self.tokenizer.bos_token_id
        if bos is not None and (not ids or ids[0] != bos or (len(ids) > 1 and ids[1] == bos)):
            raise RuntimeError(f"expected exactly one BOS ({bos}) at the start of the prompt, "
                               f"got {ids[:3]}")
        if self.image_token_id is not None and self.image_token_id in ids:
            raise RuntimeError("the tokenized prompt contains image tokens")
        runs = video_token_runs(ids, self.video_token_id)
        per_frame = check_video_token_runs(runs, frames_per_clip)
        if self.max_positions and len(ids) + self.max_new_tokens > self.max_positions:
            raise RuntimeError(f"prompt of {len(ids)} tokens + max_new_tokens {self.max_new_tokens} "
                               f"exceeds the {self.max_positions}-token context")
        gen_kwargs, seed = sampling_from_env()
        if seed is not None:
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)
        pad = self.tokenizer.pad_token_id
        gen_kwargs.update(max_new_tokens=self.max_new_tokens,
                          pad_token_id=pad if pad is not None else self.tokenizer.eos_token_id)
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = generated[0][len(ids):]
        self.last_request_info = {
            "prompt_tokens": len(ids), "new_tokens": int(len(new_tokens)),
            "frames_per_video": frames_per_clip, "video_tokens_per_video": runs,
            "video_tokens_per_frame": per_frame, "pixel_values_videos_shape": pixel_shape,
            "frame_size": [int(s) for s in frame_size] if videos else None,
            "generate": {k: v for k, v in gen_kwargs.items() if k != "pad_token_id"},
            "seed": seed,
        }
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


class HFBackend:
    name = "hf"

    def __init__(self, model_id: str, revision: str, dtype: str, max_new_tokens: int,
                 input_format: str = "images"):
        self.input_format = input_format
        self.last_request_info = None
        if input_format == "video":
            print(f"[aux_library] loading {model_id}@{revision} ({dtype}) as a video model",
                  flush=True)
            self.observer = HFVideoObserver(model_id, revision, dtype=dtype,
                                            max_new_tokens=max_new_tokens)
            self.info = dict(self.observer.info)
            return
        for path in (REPO_ROOT, os.path.join(REPO_ROOT, "src")):
            if path not in sys.path:
                sys.path.insert(0, path)
        from behavior_observer import HFObserver  # torch/transformers: observer env only
        print(f"[aux_library] loading {model_id}@{revision} ({dtype})", flush=True)
        self.observer = HFObserver(model_id, revision, dtype=dtype, max_new_tokens=max_new_tokens)
        self.info = {"observer": "behavior_observer.HFObserver"}

    def generate(self, user_text: str, frames: Sequence[str], *, video: dict | None = None,
                 **_request) -> str:
        if self.input_format == "video":
            if video is None:
                raise RuntimeError("video input format, but the request carries no video plan")
            try:
                return self.observer.observe(SYSTEM_PROMPT, video["segments"], video["clips"],
                                             video["frame_size"])
            finally:
                self.last_request_info = self.observer.last_request_info
        if video is not None:
            raise RuntimeError("image input format, but the request carries a video plan")
        return self.observer.observe(SYSTEM_PROMPT, user_text, list(frames),
                                     "visual" if frames else "text")


def model_architectures(model_id: str, revision: str) -> list | None:
    """config.json "architectures" of a model; None when they cannot be read here.

    A local directory is read directly; otherwise transformers.AutoConfig
    (which honours HF_HOME / HF_HUB_OFFLINE). None only when transformers is
    not installed (the mock and test envs); any other failure raises.
    """
    if os.path.isdir(model_id):
        with open(os.path.join(model_id, "config.json"), encoding="utf-8") as fh:
            return list(json.load(fh).get("architectures") or [])
    try:
        from transformers import AutoConfig
    except ImportError:
        return None
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    return list(getattr(config, "architectures", None) or [])


def resolve_input_format(requested: str, model_id: str, backend: str, revision: str = "main",
                         get_architectures=None) -> tuple:
    """(input format, reason) for --input-format.

    auto: video when the model id contains "video" (any case) or, for the hf
    backend, a config architectures name contains "Video" or starts with
    "PerceptionLM"; images otherwise.
    """
    if requested in INPUT_FORMATS:
        return requested, "requested"
    if requested != "auto":
        raise EmitError(f"--input-format must be auto, images or video, got {requested!r}")
    if "video" in model_id.lower():
        return "video", "auto: the model id contains 'video'"
    if backend != "hf":
        return "images", "auto: the model id does not contain 'video'"
    try:
        archs = (get_architectures or model_architectures)(model_id, revision)
    except Exception as exc:  # pylint: disable=broad-except
        raise EmitError(f"--input-format auto could not read config.architectures of {model_id} "
                        f"({type(exc).__name__}: {exc}); pass --input-format images or video") from exc
    if archs is None:
        return "images", ("auto: the model id does not contain 'video'; config architectures "
                          "unreadable here (transformers not installed)")
    video_archs = [a for a in archs if "Video" in a or a.startswith("PerceptionLM")]
    if video_archs:
        return "video", f"auto: config architectures {video_archs}"
    return "images", f"auto: config architectures {archs} name no video model"


#: Mock components. Valid ones are picked in a rotation that depends on mode
#: and seed; the others exercise every rejection path and both copy flags.
_MOCK_VALID = (
    ("torso_level", "torso close to level", "float(np.exp(-np.square(obs[1] / 0.5)))"),
    ("height_reserve", "torso well above the fall height",
     "float(np.clip((obs[0] - 0.8) / 0.6, 0.0, 1.0))"),
    ("knee_bend", "knees flexed rather than locked", "float(0.5 + 0.5 * np.tanh(-(obs[3] + obs[6])))"),
    ("thigh_spread", "thighs apart as in mid-stride", "float(np.tanh(np.abs(obs[2] - obs[5])))"),
    ("feet_flat", "both feet near their neutral angle",
     "float(np.exp(-np.square(obs[4]) - np.square(obs[7])))"),
    ("quiet_bounce", "little vertical bouncing", "float(np.exp(-np.square(obs[9])))"),
    ("smooth_joints", "moderate joint speeds", "float(np.exp(-0.01 * np.sum(np.square(obs[11:17]))))"),
    ("moving_on", "torso moving forward", "float(0.5 + 0.5 * np.tanh(obs[8] - 1.0))"),
    ("pitch_calm", "slow torso rotation", "float(np.exp(-np.square(obs[10] / 3.0)))"),
    ("counter_swing", "thighs swinging in opposite directions",
     "float(0.5 - 0.5 * np.tanh(obs[12] * obs[15]))"),
)
_MOCK_SPECIAL = {  # key -> (name, description, code)
    "action": ("low_effort", "small torques", _snippet("return float(np.exp(-np.sum(np.square(action))))")),
    "constant": ("always_half", "a constant", _snippet("return 0.5")),
    "out_of_range": ("raw_speed", "forward speed in m/s", _snippet("return float(obs[8] * 3.0)")),
    "bad_sandbox": ("imported", "uses an import",
                    "import math\n" + _snippet("return float(math.cos(obs[1]))")),
    "info_key": ("speed_info", "speed from info",
                 _snippet("return float(np.tanh(np.abs(info['x_velocity'])))")),
    "legacy": ("upright_bonus", "level torso", _snippet("return float(np.exp(-np.square(obs[1])))")),
    "hand": ("upright_hand", "level torso",
             _snippet("p = obs[1] / 0.3", "return float(np.exp(-np.square(p)))")),
    "hand_dup": ("upright_again", "level torso", _snippet("return float(np.exp(-(obs[1] / 0.3) ** 2))")),
}
_MOCK_PLAN = {  # mode -> (special components on attempt 1, on the repair attempt)
    "visual": ((), ()),
    "blank": (("action", "constant"), ()),
    "shuffled": (("out_of_range", "bad_sandbox"), ("info_key",)),
    "text": (("legacy", "hand", "hand_dup"), ()),
}


class MockBackend:
    """Deterministic stand-in for tests and plumbing smoke runs (no GPU, no torch).

    A video request goes through the same build_video_request /
    render_video_chat / check_video_prompt as the real video observer, with
    frames decoded by png_decode (cached per path and size).
    """

    name = "mock"

    def __init__(self):
        self.info = {"observer": "mock"}
        self.last_request_info = None
        self._frames: dict = {}

    def _load_frame(self, path: str, size: Sequence[int]) -> np.ndarray:
        key = (path, tuple(int(s) for s in size))
        if key not in self._frames:
            self._frames[key] = mock_load_frame(path, size)
        return self._frames[key]

    def generate(self, user_text: str, frames: Sequence[str], *, mode: str, seed: int,
                 attempt: int, n_requested: int, exclude: Sequence[str],
                 video: dict | None = None) -> str:
        specials = _MOCK_PLAN[mode][0 if attempt == 1 else 1]
        if video is not None:
            if "".join(video["segments"]) != user_text:
                raise RuntimeError("video segments do not join to the request text")
            messages, clips = build_video_request(SYSTEM_PROMPT, video["segments"], video["clips"],
                                                  video["frame_size"], self._load_frame)
            check_video_prompt(render_video_chat(messages), [c["label"] for c in video["clips"]])
            self.last_request_info = {"n_videos": len(clips),
                                      "video_shapes": [list(c.shape) for c in clips]}
        if mode == "text":
            evidence = "telemetry: top vs bottom parents"
        elif video is not None:
            evidence = f"videos 1-{len(video['clips'])}"
        else:
            evidence = f"images 1-{len(frames)}"
        comps = [{"name": _MOCK_SPECIAL[k][0], "description": _MOCK_SPECIAL[k][1],
                  "evidence": evidence, "code": _MOCK_SPECIAL[k][2]} for k in specials]
        offset = (3 * seed + MODES.index(mode) + 5 * attempt) % len(_MOCK_VALID)
        pool = [_MOCK_VALID[(offset + i) % len(_MOCK_VALID)] for i in range(len(_MOCK_VALID))]
        for name, desc, body in pool:
            if len(comps) >= n_requested:
                break
            if name not in exclude:
                comps.append({"name": name, "description": desc, "evidence": evidence,
                              "code": _snippet(f"return {body}")})
        return "```json\n" + json.dumps({"components": comps}, indent=1) + "\n```"


# --------------------------------------------------------------------------- #
# Emission
# --------------------------------------------------------------------------- #
def emit_sample(ev: Evidence, backend, *, mode: str, sample: int, seed: int,
                n_components: int, temperature: float, top_p: float, model_id: str,
                out_dir: str, input_format: str = "images",
                frame_size: Sequence[int] | None = None) -> dict:
    """One library for (mode, sample). Never raises on a model failure.

    Video format: the frames are planned exactly as for images (plan_images:
    same slots, same permutation, same image_order) and cut into one clip per
    parent; the backend gets ``video={"segments", "clips", "frame_size"}``.
    """
    started = time.time()
    frames, image_order = plan_images(mode, ev.parents, seed, out_dir)
    segments = build_prompt_segments(ev, mode, n_components, input_format)
    user_text = "".join(segments)
    clips: list = []
    if input_format == "video" and frames:
        clips = plan_clips(ev.parents, frames, render_video_labels(ev.parents))
        if frame_size is None:
            frame_size = video_frame_size(ev.parents)
    accepted: list = []
    rejected: list = []
    norms: dict = {}
    raw_responses, attempt_log = [], []
    error = None
    repair_text = None
    text = user_text
    for attempt in (1, 2):
        n_requested = n_components - len(accepted)
        request = {"mode": mode, "seed": seed, "attempt": attempt, "n_requested": n_requested,
                   "exclude": [c["name"] for c in accepted]}
        if input_format == "video":
            # The repair request follows the last segment, after every video.
            request["video"] = {"segments": segments[:-1] + [segments[-1] + (repair_text or "")],
                                "clips": clips,
                                "frame_size": tuple(frame_size) if clips else None}
        if hasattr(backend, "last_request_info"):
            backend.last_request_info = None
        try:
            with _sampling_env(temperature, top_p, seed):
                raw = backend.generate(text, frames, **request)
        except Exception as exc:  # pylint: disable=broad-except
            error = f"backend failed on attempt {attempt}: {type(exc).__name__}: {exc}"
            print(f"[aux_library] {mode} s{sample}: {error}\n{traceback.format_exc()}", flush=True)
            break
        request_info = getattr(backend, "last_request_info", None)
        raw = raw if isinstance(raw, str) else str(raw)
        raw_responses.append(raw[:RAW_RESPONSE_CHARS])
        n_before, r_before = len(accepted), len(rejected)
        parse_error = None
        try:
            items = parse_components(raw)
        except ValueError as exc:
            items, parse_error = [], str(exc)
        screen_components(items, ev=ev, n_target=n_components, attempt=attempt,
                          accepted=accepted, rejected=rejected, norms=norms)
        attempt_log.append({"attempt": attempt, "requested": n_requested, "returned": len(items),
                            "accepted": len(accepted) - n_before,
                            "rejected": len(rejected) - r_before, "parse_error": parse_error})
        if request_info is not None:
            attempt_log[-1]["request"] = request_info
        if len(accepted) >= n_components or attempt == 2:
            break
        problem = (f"It could not be parsed as the requested JSON object: {parse_error}"
                   if parse_error else
                   f"Only {len(accepted)} of the {n_components} components passed the checks.")
        repair_text = repair_request(problem, accepted, rejected[r_before:],
                                     n_components - len(accepted))
        text = user_text + repair_text

    usable = len(accepted) >= MIN_USABLE
    parents = {p.pid: {"gene_id": p.gene_id, "role": p.role, "fitness": p.fitness,
                       "capture_return": p.capture_return, "n_frames": len(p.frames)}
               for p in ev.parents}
    record = {
        "schema": LIBRARY_SCHEMA,
        "name": f"vlm_{mode}_s{sample}",
        "source": "text" if mode == "text" else "vlm",
        "mode": mode,
        "sample": sample,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "model_id": model_id,
        "backend": backend.name,
        "env": ev.env_id,
        "prompt_revision": PROMPT_REVISION,
        "prompt_hash": prompt_hash(user_text),
        "input_format": input_format,
        "n_images": len(frames),
        "image_order": image_order,
        "n_videos": len(clips),
        # Per video: the parent its label names and the image_order entries
        # (1-based image_index) of its frames, which say what was really shown.
        "videos": [{"video_index": c["video_index"], "parent": c["parent"], "role": c["role"],
                    "label": c["label"].strip(), "n_frames": len(c["paths"]),
                    "image_indices": c["image_indices"]} for c in clips],
        # Character offsets in "prompt" where the videos sit, in order.
        "video_offsets": ([sum(len(s) for s in segments[:k + 1]) for k in range(len(clips))]
                          if clips else None),
        "video_frame_size": [int(s) for s in frame_size] if clips else None,
        "shuffle_seed": seed if mode == "shuffled" else None,
        "parents": parents,
        "validation_states": {"source": ev.states.source, "synthetic": ev.states.synthetic,
                              "n_states": len(ev.states.infos)},
        "n_components_requested": n_components,
        "n_valid": len(accepted),
        "usable": usable,
        "components": accepted if usable else [],
        "unused_valid_components": [] if usable else accepted,
        "rejected": rejected,
        "attempts": len(raw_responses),
        "attempt_log": attempt_log,
        "raw_responses": raw_responses,
        "error": error,
        "system_prompt": SYSTEM_PROMPT,
        "prompt": user_text,
        "repair_request": repair_text,
        "duration_sec": round(time.time() - started, 3),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    return record


def _write_json(path: str, payload: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def summarize(records: Sequence[tuple], *, modes: Sequence[str], config: dict) -> dict:
    per_mode = {}
    for mode in modes:
        recs = [(f, r) for f, r in records if r["mode"] == mode]
        comps = [c for _, r in recs for c in r["components"] + r["unused_valid_components"]]

        def rate(flag):
            return (sum(c["flags"][flag] for c in comps) / len(comps)) if comps else None

        per_mode[mode] = {
            "samples": len(recs),
            "usable": sum(r["usable"] for _, r in recs),
            "mean_valid_components": (float(np.mean([r["n_valid"] for _, r in recs]))
                                      if recs else None),
            "mean_rejected_components": (float(np.mean([len(r["rejected"]) for _, r in recs]))
                                         if recs else None),
            "repaired": sum(r["attempts"] > 1 for _, r in recs),
            "errors": sum(bool(r["error"]) for _, r in recs),
            "matches_hand_rate": rate("matches_hand"),
            "matches_legacy_example_rate": rate("matches_legacy_example"),
            "libraries": [f for f, _ in recs],
            "usable_libraries": [f for f, r in recs if r["usable"]],
        }
    return {"schema": "aux-library-emit-summary-v1", **config, "per_mode": per_mode,
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _csv(value: str) -> list:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--capture-root", required=True,
                   help="directory with <gene_id>/{telemetry.json,frames/,states.npz}")
    p.add_argument("--top-gene-ids", required=True, help="comma-separated high-fitness parents")
    p.add_argument("--bottom-gene-ids", required=True, help="comma-separated low-fitness parents")
    p.add_argument("--env-id", default="Walker2d-v5", choices=sorted(ENV_SPECS))
    p.add_argument("--modes", default=",".join(MODES), help=f"subset of {','.join(MODES)}")
    p.add_argument("--samples", type=int, default=1, help="libraries per mode")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed-base", type=int, default=0, help="sample k uses seed seed_base + k")
    p.add_argument("--model-id", default="google/gemma-3-27b-it")
    p.add_argument("--model-revision", default="main")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--backend", default="hf", choices=("hf", "mock"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-frames-per-parent", type=int, default=12)
    p.add_argument("--n-components", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--fitness-map", default=None,
                   help='JSON file {"gene_id": fitness}; labels then show eval returns')
    p.add_argument("--input-format", default="auto", choices=("auto",) + INPUT_FORMATS,
                   help="images: one image per frame (Gemma-3); video: one video per parent for "
                        "a video-native model (LLaVA-NeXT-Video); auto: video when the model id "
                        "contains 'video' or (hf) its config architectures name a Video or PerceptionLM model")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    modes = _csv(args.modes)
    bad = [m for m in modes if m not in MODES]
    if not modes or bad or len(set(modes)) != len(modes):
        parser.error(f"--modes must be distinct entries of {MODES}, got {args.modes!r}")
    top_ids, bottom_ids = _csv(args.top_gene_ids), _csv(args.bottom_gene_ids)
    if not top_ids or not bottom_ids:
        parser.error("need at least one top and one bottom parent: the prompt is a contrast")
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    if not MIN_USABLE <= args.n_components <= MAX_COMPONENTS:
        parser.error(f"--n-components must be in [{MIN_USABLE}, {MAX_COMPONENTS}]")
    if args.max_frames_per_parent < 1:
        parser.error("--max-frames-per-parent must be >= 1")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("need --temperature >= 0 and 0 < --top-p <= 1")
    if args.temperature == 0 and args.samples > 1:
        parser.error("--temperature 0 is greedy decoding: every sample would be identical")
    if not os.path.isdir(args.capture_root):
        parser.error(f"--capture-root {args.capture_root} is not a directory")

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")

    try:
        input_format, input_format_reason = resolve_input_format(
            args.input_format, args.model_id, args.backend, args.model_revision)
        print(f"[aux_library] input format: {input_format} ({input_format_reason})", flush=True)
        spec = ENV_SPECS[args.env_id]
        fitness_map = None
        if args.fitness_map:
            with open(args.fitness_map, encoding="utf-8") as fh:
                fitness_map = json.load(fh)
            if not isinstance(fitness_map, dict):
                raise EmitError("--fitness-map must hold a JSON object {gene_id: fitness}")
        parents = load_parents(args.capture_root, top_ids, bottom_ids, args.env_id, fitness_map,
                               args.max_frames_per_parent,
                               need_frames=any(m in IMAGE_MODES for m in modes))
        states = load_states(parents, spec)
        ev = Evidence(env_id=args.env_id, spec=spec, parents=parents, states=states,
                      template=load_template(spec["robot"]),
                      telemetry_text=render_telemetry(parents),
                      ranges_text=render_state_ranges(states, spec),
                      leg_colors=common_leg_colors(parents),
                      hand_norms=hand_library_norms(),
                      legacy_norms=_norm_index(LEGACY_EXAMPLE_CODES))
        os.makedirs(args.out_dir, exist_ok=True)
        frame_size = None
        if input_format == "video" and any(m in IMAGE_MODES for m in modes):
            frame_size = video_frame_size(parents)
            counts = {p.pid: len(p.frames) for p in parents}
            if args.backend == "hf" and len(set(counts.values())) > 1:
                # transformers' video processors stack the clips into one tensor
                raise EmitError(f"the video format needs the same number of frames for every "
                                f"parent, got {counts}")
        for mode in modes:  # fail on template/frame problems before loading a model
            segments = build_prompt_segments(ev, mode, args.n_components, input_format)
            frames, _ = plan_images(mode, parents, args.seed_base, args.out_dir)
            if input_format == "video" and frames:
                clips = plan_clips(parents, frames, render_video_labels(parents))
                build_video_request(SYSTEM_PROMPT, segments, clips, frame_size,
                                    lambda path, size: np.zeros((size[1], size[0], 3), np.uint8))
    except (EmitError, OSError, ValueError) as exc:  # ValueError covers bad JSON / npz
        print(f"[aux_library] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    print(f"[aux_library] validation states: {states.source}", flush=True)
    if states.synthetic or len(set(states.parent)) < len(parents):
        print("[aux_library] WARNING: some parents have no states.npz; component checks "
              "are weaker than intended", flush=True)

    backend = (MockBackend() if args.backend == "mock" else
               HFBackend(args.model_id, args.model_revision, args.dtype, args.max_new_tokens,
                         input_format=input_format))

    records = []
    for mode in modes:
        for k in range(args.samples):
            seed = args.seed_base + k
            record = emit_sample(ev, backend, mode=mode, sample=k, seed=seed,
                                 n_components=args.n_components, temperature=args.temperature,
                                 top_p=args.top_p, model_id=args.model_id, out_dir=args.out_dir,
                                 input_format=input_format, frame_size=frame_size)
            fname = f"library_{mode}_s{k}.json"
            _write_json(os.path.join(args.out_dir, fname), record)
            records.append((fname, record))
            print(f"[aux_library] {fname}: valid={record['n_valid']} "
                  f"rejected={len(record['rejected'])} attempts={record['attempts']} "
                  f"usable={record['usable']}"
                  + (f" error={record['error']}" if record["error"] else ""), flush=True)

    produced = {f for f, _ in records}
    stale = sorted(f for f in os.listdir(args.out_dir)
                   if re.match(r"library_.*\.json$", f) and f not in produced)
    if stale:
        print(f"[aux_library] WARNING: {args.out_dir} also holds libraries from an earlier run "
              f"({', '.join(stale[:5])}{'...' if len(stale) > 5 else ''}); "
              "summary.json lists only this run's files", flush=True)
    config = {
        "env": args.env_id, "backend": args.backend, "model_id": args.model_id,
        "model_revision": args.model_revision, "modes": modes, "samples": args.samples,
        "seed_base": args.seed_base, "temperature": args.temperature, "top_p": args.top_p,
        "n_components": args.n_components, "max_frames_per_parent": args.max_frames_per_parent,
        "max_new_tokens": args.max_new_tokens,
        "input_format": input_format, "input_format_requested": args.input_format,
        "input_format_reason": input_format_reason,
        "video_frame_size": list(frame_size) if frame_size else None,
        "video_chat_template": VIDEO_CHAT_TEMPLATE if input_format == "video" else None,
        "backend_info": getattr(backend, "info", None),
        "prompt_revision": PROMPT_REVISION,
        "parents": {p.pid: {"gene_id": p.gene_id, "role": p.role, "fitness": p.fitness,
                            "capture_return": p.capture_return} for p in parents},
        "validation_states": {"source": states.source, "synthetic": states.synthetic,
                              "n_states": len(states.infos)},
    }
    summary = summarize(records, modes=modes, config=config)
    _write_json(os.path.join(args.out_dir, "summary.json"), summary)
    n_usable = sum(r["usable"] for _, r in records)
    print(f"[aux_library] {n_usable}/{len(records)} usable libraries -> {args.out_dir}", flush=True)
    if not n_usable:
        print("[aux_library] ERROR: no usable library was produced; see summary.json",
              file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
