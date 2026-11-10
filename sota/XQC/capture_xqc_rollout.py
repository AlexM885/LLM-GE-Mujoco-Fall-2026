"""Capture an XQC-trained actor's rollout for the VLM observer.

Rolls out one parallel seed of a trained XQC run deterministically (temperature 0)
on the plain, unshaped env and writes what the VLM observer and the aux-reward
library author read:

  OUT/frames/frame_<order>_ep<e>_step<t>.png   rendered frames (not with --no-render)
  OUT/telemetry.json   per-episode summaries, the frame index, a strided series
  OUT/states.npz       every step of every episode in one file (see below)
  OUT/manifest.json    written last: its presence marks a finished capture

Steps. ``step`` t counts env steps taken since reset (1-based), everywhere: a frame,
a states.npz row and ``termination_step`` labelled t all show the state after t
steps, t * dt seconds into the episode (Walker2d dt = 0.008 s).

Frames (--frame-mode):
  clip     (default) a contiguous window: steps clip_start, clip_start + stride, ...,
           clip_frames frames (default 400..538 every 6 steps, about one gait
           cycle of mid-episode locomotion after the start-up transient). If the
           episode terminates before the window ends, the clip is instead the last
           clip_frames frames before termination at the same stride, so a falling
           parent is shown falling (one ending before the first such step keeps
           its final frame). The episode summary's ``clip_source`` says which
           ("window" or "tail").
  bookend  the previous behaviour: the first start_n and the last end_n frames of
           those rendered every render_stride steps.
The steps kept are decided by FramePlan.select from the episode length alone, so
``frame_steps`` in each episode summary is meaningful with --no-render too.
Frames are written for every episode unless --render-episodes N limits them to
the first N (the later episodes still go to states.npz and telemetry.json, and
their summaries keep ``frame_steps``; frame_index lists only written frames).
Frame labels: each telemetry["frames"] entry carries its episode and step, and
the file name repeats them. The step is never drawn into the image: a
shuffled-frames control would otherwise hand the VLM the true order.

--recolor-legs paints each leg's geoms one colour so the VLM can tell the legs
apart (by geom name, see LEG_COLORS; telemetry["leg_colors"] records the mapping):
  Walker2d     red  = left leg  (thigh_left_geom, leg_left_geom, foot_left_geom)
               blue = right leg (thigh_geom, leg_geom, foot_geom)
  HalfCheetah  blue = back leg  (bthigh, bshin, bfoot)
               red  = front leg (fthigh, fshin, ffoot)
Unrecoloured, Walker2d's right leg has the torso's tan and its left leg is mauve,
and the cheetah's legs share one palette: nothing tells the VLM which is which.

states.npz (N = total steps over all episodes; row i is the state after step i):
  obs (N, obs_dim) float32 observation returned by that step; action (N, act_dim)
  float32; episode, step int32; x_position, x_velocity, reward, reward_forward
  (Walker2d reward_forward / HalfCheetah reward_run), reward_ctrl, reward_survive
  (v5 reward_survive / v4 reward_healthy; zeros when the env has none), torso_z,
  pitch float64; terminated uint8 (1 on the terminating step); foot_contact
  (N, n_feet) uint8; foot_geom_names (n_feet,) str. One file, never per-step
  files: PACE scratch is file-count limited.

Torso height and pitch come from the qpos slots of the rootz / rooty joints (the
planar Walker2d / HalfCheetah / Hopper roots); qpos[0] is rootx, the x position.

Usage:
    python capture_xqc_rollout.py --run-dir $XQC_RUNS/llmge/<gene_id> --seed-index 0 \
        --env Walker2d-v5 --out-dir <captures>/<gene_id> --episodes 2 --recolor-legs

Requires the XQC venv (JAX + flax + the XQC package). Rendering needs MUJOCO_GL=egl
on a GPU node (the default here); --no-render needs no GL at all.
"""
import argparse
import collections
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

# Make sure the XQC package resolves whether we run from /sota/XQC or elsewhere.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Nothing under xqc.envs (or llmge_descriptors, which imports it) is imported at
# module level: dm_control picks its GL backend on import, so main() has to set
# MUJOCO_GL first.

FRAME_MODES = ("clip", "bookend")

#: Env family (env id up to the first "-") -> (colour, limb, geom names) per leg.
LEG_COLORS = {
    "Walker2d": (("red", "left leg", ("thigh_left_geom", "leg_left_geom", "foot_left_geom")),
                 ("blue", "right leg", ("thigh_geom", "leg_geom", "foot_geom"))),
    "HalfCheetah": (("blue", "back leg", ("bthigh", "bshin", "bfoot")),
                    ("red", "front leg", ("fthigh", "fshin", "ffoot"))),
}
RGBA = {"red": (0.85, 0.12, 0.12, 1.0), "blue": (0.12, 0.32, 0.9, 1.0)}


# --------------------------------------------------------------------------- #
# Agent construction + checkpoint load
# --------------------------------------------------------------------------- #

def load_run_config(run_dir):
    """The run's config: config.json (train_xqc.py rewrites it, resolved, on every
    start) or else the newest hydra config.yaml (a resumed run has several)."""
    from omegaconf import OmegaConf

    cfg_json = run_dir / "config.json"
    if cfg_json.exists():
        with open(cfg_json) as f:
            return OmegaConf.create(json.load(f))
    yamls = sorted((run_dir / "hydra").rglob(".hydra/config.yaml"), key=lambda p: p.stat().st_mtime)
    if not yamls:
        raise FileNotFoundError(
            f"No config.json or hydra config.yaml under {run_dir}; cannot rebuild agent.")
    return OmegaConf.load(yamls[-1])


def build_agent_from_run_dir(run_dir, env_name):
    """Rebuild the XQC learner matching the agent-config found in run_dir and
    load its latest checkpoint. Mirrors the agent construction in train_xqc.py.
    """
    from omegaconf import OmegaConf
    from xqc import checkpoint as xqc_ckpt
    from xqc.agents.xqc.xqc_learner import XQCLearner
    from xqc.envs.envs import make_env

    run_dir = Path(run_dir)
    cfg = load_run_config(run_dir)
    trained_on = cfg.get("env", {}).get("name")
    if trained_on and trained_on != env_name:
        # Same obs/action sizes (Walker2d vs HalfCheetah: 17/6) would roll out
        # without error and capture a meaningless policy.
        raise ValueError(f"{run_dir} was trained on {trained_on}, not {env_name}")

    env = make_env(env_name, seed=0, aux_reward=False)
    obs_space = env.observation_space
    act_space = env.action_space
    env.close()

    num_seeds = int(cfg.get("num_seeds", 10))
    seed = int(cfg.get("seed", 0))
    updates_per_step = int(cfg.get("updates_per_step", 2))
    action_repeat = int(cfg.env.get("action_repeat", 1))
    num_interactions = int(cfg.get("max_steps", 1_000_000)) // max(action_repeat, 1)

    agent_kwargs = OmegaConf.to_container(cfg.agent, resolve=True)
    agent_kwargs.update({
        "seed": seed,
        "num_seeds": num_seeds,
        "updates_per_step": updates_per_step,
        "num_interactions": num_interactions,
        "observations": obs_space.sample()[None],
        "actions": act_space.sample()[None],
    })
    agent = XQCLearner(**agent_kwargs)

    # Find latest checkpoint and load its agent-state leaves. A finished run
    # (final_checkpoint=false, save_actor=true) keeps an older periodic
    # checkpoint next to the final actor.pkl; the actor is then the newer policy.
    ckpt_dir = xqc_ckpt.find_latest(run_dir)
    actor_path = run_dir / "actor.pkl"
    if ckpt_dir is not None and actor_path.exists():
        try:
            with open(actor_path, "rb") as f:
                actor_step = int(pickle.load(f).get("env_step", -1))
            ckpt_step = int(xqc_ckpt.read_state(ckpt_dir).get("env_step", -1))
        except Exception as exc:  # pylint: disable=broad-except
            raise RuntimeError(f"cannot compare actor.pkl with checkpoint {ckpt_dir}: {exc}") from exc
        if actor_step >= ckpt_step:
            print(f"[capture] actor.pkl (env_step {actor_step}) is newer than checkpoint "
                  f"{ckpt_dir} (env_step {ckpt_step}); using the actor", flush=True)
            ckpt_dir = None
    if ckpt_dir is None:
        # LLM-GE genes keep no checkpoint, only the trained actor (save_actor=true,
        # as sota/XQC/render_actor.py loads it); the actor is all a rollout needs.
        actor_path = run_dir / "actor.pkl"
        if not actor_path.exists():
            raise FileNotFoundError(f"No complete checkpoint or actor.pkl under {run_dir}")
        with open(actor_path, "rb") as f:
            actor = pickle.load(f)
        agent.actor = agent.actor.replace(params=actor["params"], batch_stats=actor["batch_stats"])
        print(f"[capture] loaded actor from {actor_path} (num_seeds={num_seeds})", flush=True)
        return agent, num_seeds
    with open(Path(ckpt_dir) / "agent.pkl", "rb") as f:
        leaves = pickle.load(f)
    xqc_ckpt.load_agent_state(agent, leaves)
    print(f"[capture] loaded agent from {ckpt_dir} (num_seeds={num_seeds})", flush=True)
    return agent, num_seeds


# --------------------------------------------------------------------------- #
# Which steps get a frame
# --------------------------------------------------------------------------- #

class FramePlan:
    """Which steps to render while an episode runs and which frames to keep.

    ``wants(t)`` is asked online, before the episode length is known; the frames
    it asks for go into a head list (first ``head_len``) and a tail ring buffer
    (last ``tail_len``), which together always hold every step ``select`` can
    return. ``select(steps)`` is a pure function of the episode length.
    """

    def __init__(self, mode="clip", clip_start=400, clip_frames=24, clip_stride=6,
                 render_stride=5, start_n=4, end_n=4):
        if mode not in FRAME_MODES:
            raise ValueError(f"frame mode {mode!r} not in {FRAME_MODES}")
        if mode == "clip" and (clip_start < 1 or clip_frames < 1 or clip_stride < 1):
            raise ValueError(f"clip needs start >= 1, frames >= 1, stride >= 1; got "
                             f"start={clip_start} frames={clip_frames} stride={clip_stride}")
        if mode == "bookend" and (render_stride < 1 or start_n < 0 or end_n < 0
                                  or start_n + end_n < 1):
            raise ValueError(f"bookend needs render_stride >= 1 and start_n + end_n >= 1; got "
                             f"render_stride={render_stride} start_n={start_n} end_n={end_n}")
        self.mode = mode
        self.clip_start, self.clip_frames, self.clip_stride = clip_start, clip_frames, clip_stride
        self.render_stride, self.start_n, self.end_n = render_stride, start_n, end_n
        self._window_end = clip_start + (clip_frames - 1) * clip_stride

    @property
    def window(self):
        """The clip's nominal steps."""
        return list(range(self.clip_start, self._window_end + 1, self.clip_stride))

    @property
    def last_needed_step(self):
        """Clip: the window's last step, so episodes must be at least this long."""
        return self._window_end if self.mode == "clip" else 1

    @property
    def head_len(self):
        return 0 if self.mode == "clip" else self.start_n

    @property
    def tail_len(self):
        return self.clip_frames if self.mode == "clip" else self.end_n

    @property
    def _first_grid_step(self):
        if self.mode == "clip":
            return (self.clip_start - 1) % self.clip_stride + 1
        return 1

    def _grid(self, steps):
        """Steps 1..steps on this mode's render grid."""
        stride = self.clip_stride if self.mode == "clip" else self.render_stride
        return list(range(self._first_grid_step, steps + 1, stride))

    def wants(self, t, done=False):
        """Render step t? ``done``: the episode ends at t."""
        if self.mode == "clip":
            # The grid before the window only feeds the early-termination tail;
            # past the window's end nothing more can be kept. An episode over
            # before the first grid step still keeps its last frame.
            on_grid = t <= self._window_end and (t - self.clip_start) % self.clip_stride == 0
            return on_grid or (done and t < self._first_grid_step)
        return (t - 1) % self.render_stride == 0

    def select(self, steps):
        """(kept steps, source) for an episode that lasted ``steps`` steps.

        source is "window" (the clip window completed), "tail" (the episode ended
        first: the last clip_frames grid steps up to its end, or just its last
        step if it ended before the grid's first) or "bookend".
        """
        if self.mode == "clip":
            if steps >= self._window_end:
                return self.window, "window"
            return self._grid(steps)[-self.clip_frames:] or [steps], "tail"
        grid = self._grid(steps)
        tail = grid[len(grid) - self.end_n:] if self.end_n else []
        return sorted(set(grid[:self.start_n]) | set(tail)), "bookend"


# --------------------------------------------------------------------------- #
# Env helpers
# --------------------------------------------------------------------------- #

def recolor_legs(env, env_name):
    """Paint each leg's geoms a solid colour (LEG_COLORS); returns {colour: limb}.

    Changes only the model's geom_rgba (these geoms have no material), which
    survives env.reset. Raises for an env without a known leg mapping.
    """
    family = env_name.split("-")[0]
    if family not in LEG_COLORS:
        raise ValueError(f"--recolor-legs has no leg mapping for {env_name} "
                         f"(known: {sorted(LEG_COLORS)})")
    model = env.unwrapped.model
    legend = {}
    for colour, limb, names in LEG_COLORS[family]:
        for name in names:
            try:
                geom = model.geom(name)
            except KeyError as exc:
                raise ValueError(f"{env_name} has no geom {name!r} to recolour") from exc
            model.geom_rgba[geom.id] = RGBA[colour]
        legend[colour] = limb
    return legend


def torso_qpos_indices(env, env_name=""):
    """qpos indices of torso height and pitch: the rootz / rooty joints.

    qpos[0] is rootx (x position) on the planar robots, so reading height from
    qpos[0] (as this script once did) reports distance travelled instead.
    """
    model = env.unwrapped.model
    try:
        return int(model.joint("rootz").qposadr[0]), int(model.joint("rooty").qposadr[0])
    except KeyError:
        print(f"[capture] WARNING: {env_name} has no rootz/rooty joints; torso height and "
              "pitch fall back to qpos[1] / qpos[2]", flush=True)
        return 1, 2


def _downscale(frame, max_side):
    """Antialiased resize so the long side is at most max_side."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    from PIL import Image
    scale = max_side / float(max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(frame).resize(size, Image.LANCZOS))


# --------------------------------------------------------------------------- #
# Per-episode rollout
# --------------------------------------------------------------------------- #

def rollout_single_seed(agent, num_seeds, env_name, seed_index, episode_index, reset_seed,
                        max_steps, plan, max_side=448, render=True, recolor=False,
                        series_stride=5):
    """Roll out one parallel-seed slice of the agent for one episode.

    Returns (frames, summary, series, states, leg_colors): frames is the kept
    [(step, image)] (empty without render), states a dict of per-step arrays
    (module docstring), leg_colors {colour: limb} or None.
    """
    from llmge_descriptors import (
        make_env, get_foot_geom_ids, feet_in_contact, _x_position, _forward_reward,
    )
    from xqc.envs.multi_aux import find_aux_wrapper

    # Plain reward: the telemetry describes the gene's real (fitness) behaviour.
    env = make_env(env_name, seed=reset_seed, aux_reward=False)
    if find_aux_wrapper(env) is not None:
        raise RuntimeError("capture env carries aux reward shaping")
    leg_colors = recolor_legs(env, env_name) if recolor else None
    foot_ids, foot_names = get_foot_geom_ids(env)
    z_idx, pitch_idx = torso_qpos_indices(env, env_name)
    dt = float(env.unwrapped.dt)

    obs, reset_info = env.reset(seed=reset_seed)
    start_x = prev_x = _x_position(env, reset_info)

    head, tail = [], collections.deque(maxlen=plan.tail_len)
    series = []
    rows = collections.defaultdict(list)
    terminated = False
    steps = 0
    for t in range(1, max_steps + 1):
        # XQC's actor evaluates all num_seeds in one vmapped call: feed the same
        # observation to every slot and keep the requested seed's action.
        obs_broadcast = np.broadcast_to(obs.astype(np.float32), (num_seeds, obs.shape[0])).copy()
        action = np.asarray(agent.sample_actions(obs_broadcast, temperature=0.0))[seed_index]

        obs, reward, term, trunc, info = env.step(action)
        steps, terminated = t, bool(term)
        qpos = env.unwrapped.data.qpos
        x = _x_position(env, info)
        x_vel = info.get("x_velocity")
        x_vel = float(x_vel) if x_vel is not None else (x - prev_x) / dt
        prev_x = x
        survive = info.get("reward_survive", info.get("reward_healthy"))

        rows["obs"].append(np.asarray(obs, dtype=np.float32))
        rows["action"].append(np.asarray(action, dtype=np.float32))
        rows["step"].append(t)
        rows["x_position"].append(x)
        rows["x_velocity"].append(x_vel)
        rows["reward"].append(float(reward))
        rows["reward_forward"].append(_forward_reward(info))
        rows["reward_ctrl"].append(float(info.get("reward_ctrl", 0.0)))
        rows["reward_survive"].append(float(survive) if survive is not None else 0.0)
        rows["torso_z"].append(float(qpos[z_idx]))
        rows["pitch"].append(float(qpos[pitch_idx]))
        rows["terminated"].append(int(terminated))
        rows["foot_contact"].append(feet_in_contact(env, foot_ids))

        if render and plan.wants(t, done=bool(term or trunc)):
            raw = env.render()
            if raw is None:
                raise RuntimeError(f"{env_name} render() returned None (render_mode not rgb_array?)")
            frame = _downscale(np.asarray(raw), max_side)
            if len(head) < plan.head_len:
                head.append((t, frame))
            tail.append((t, frame))
        if (t - 1) % series_stride == 0:
            series.append({"step": t, "reward": float(reward), "x_velocity": x_vel,
                           "ctrl_cost": -rows["reward_ctrl"][-1],
                           "torso_z": rows["torso_z"][-1], "pitch": rows["pitch"][-1]})
        if term or trunc:
            break
    env.close()

    frame_steps, source = plan.select(steps)
    frames = []
    if render:
        rendered = dict(head + list(tail))
        missing = [t for t in frame_steps if t not in rendered]
        if missing:
            raise RuntimeError(f"frame plan selected unrendered steps {missing}")
        frames = [(t, rendered[t]) for t in frame_steps]

    n = len(rows["step"])
    states = {
        "obs": np.stack(rows["obs"]),
        "action": np.stack(rows["action"]),
        "episode": np.full(n, episode_index, dtype=np.int32),
        "step": np.asarray(rows["step"], dtype=np.int32),
        "terminated": np.asarray(rows["terminated"], dtype=np.uint8),
        "foot_contact": np.asarray(rows["foot_contact"], dtype=np.uint8).reshape(n, len(foot_ids)),
    }
    for key in ("x_position", "x_velocity", "reward", "reward_forward", "reward_ctrl",
                "reward_survive", "torso_z", "pitch"):
        states[key] = np.asarray(rows[key], dtype=np.float64)

    summary = {
        "index": int(episode_index),
        "seed": int(reset_seed),
        "return": float(states["reward"].sum()),
        "steps": int(steps),
        "terminated": terminated,
        "termination_step": int(steps) if terminated else None,
        "distance": float(states["x_position"][-1] - start_x),
        "mean_torso_z": float(states["torso_z"].mean()),
        "final_torso_z": float(states["torso_z"][-1]),
        "mean_pitch": float(states["pitch"].mean()),
        "final_pitch": float(states["pitch"][-1]),
        "mean_control_cost": float(-states["reward_ctrl"].sum() / steps),
        "return_forward": float(states["reward_forward"].sum()),
        "return_healthy": float(states["reward_survive"].sum()),
        "return_ctrl": float(states["reward_ctrl"].sum()),
        "foot_geom_names": foot_names,
        "frame_steps": [int(t) for t in frame_steps],
        "clip_source": source,
        "dt": dt,
    }
    contact_share = states["foot_contact"].mean(axis=0)
    for i in range(len(foot_ids)):
        summary[f"foot_contact_{i}"] = float(contact_share[i])
    return frames, summary, series, states, leg_colors


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _write_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", required=True,
                   help="Trained XQC run_dir (checkpoints/ or actor.pkl, plus config.json)")
    p.add_argument("--seed-index", type=int, required=True,
                   help="Which parallel seed (0..num_seeds-1) to roll out")
    p.add_argument("--env", default=None,
                   help="Env id; defaults to the run's own env and must match it")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--base-reset-seed", type=int, default=1000)
    p.add_argument("--frame-mode", choices=FRAME_MODES, default="clip")
    p.add_argument("--clip-start", type=int, default=400, help="clip: first window step")
    p.add_argument("--clip-frames", type=int, default=24, help="clip: frames per episode")
    p.add_argument("--clip-stride", type=int, default=6, help="clip: steps between frames")
    p.add_argument("--render-stride", type=int, default=5,
                   help="bookend: steps between rendered frames; also the telemetry series stride")
    p.add_argument("--start-n", type=int, default=4, help="bookend: frames from the start")
    p.add_argument("--end-n", type=int, default=4, help="bookend: frames from the end")
    p.add_argument("--max-side", type=int, default=448, help="downscale frames to this long side")
    p.add_argument("--recolor-legs", action="store_true",
                   help="paint the legs red/blue by geom name (Walker2d, HalfCheetah)")
    p.add_argument("--no-render", action="store_true",
                   help="never call env.render (no frames written); telemetry and states only")
    p.add_argument("--render-episodes", type=int, default=None, metavar="N",
                   help="write frames for the first N episodes only (default: every episode)")
    args = p.parse_args(argv)
    if args.render_episodes is not None and args.render_episodes < 1:
        p.error("--render-episodes must be >= 1 (use --no-render for no frames)")
    if args.episodes < 1 or args.max_steps < 1 or args.render_stride < 1 or args.max_side < 16:
        p.error("--episodes, --max-steps and --render-stride must be >= 1, --max-side >= 16")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.no_render:
        # No GL backend is needed, and pace/env.sh's MUJOCO_GL=egl would make
        # dm_control's import fail on a node without libEGL.
        os.environ["MUJOCO_GL"] = "disable"
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")  # headless on PACE GPU nodes
    plan = FramePlan(args.frame_mode, args.clip_start, args.clip_frames, args.clip_stride,
                     args.render_stride, args.start_n, args.end_n)

    run_dir = Path(args.run_dir)
    env_name = args.env or load_run_config(run_dir).env.name
    from xqc.envs.envs import make_env
    probe = make_env(env_name, seed=0, aux_reward=False)
    limit = getattr(probe.spec, "max_episode_steps", None) or args.max_steps
    if args.recolor_legs:
        recolor_legs(probe, env_name)  # fail before any rollout
    probe.close()
    horizon = min(args.max_steps, limit)
    if plan.last_needed_step > horizon:
        raise ValueError(f"clip window ends at step {plan.last_needed_step} but episodes stop "
                         f"by step {horizon}; lower --clip-start/--clip-frames/--clip-stride")

    agent, num_seeds = build_agent_from_run_dir(run_dir, env_name)
    if args.seed_index < 0 or args.seed_index >= num_seeds:
        raise ValueError(f"--seed-index {args.seed_index} out of range for num_seeds={num_seeds}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Re-capturing: drop the completion marker first, so a run that dies midway
    # is not taken for finished (vlm_generation.sbatch skips dirs with a
    # manifest), then the old frames, whose names (they carry the steps) the new
    # capture would not overwrite.
    (out_dir / "manifest.json").unlink(missing_ok=True)
    frames_dir = out_dir / "frames"
    if frames_dir.is_dir():
        for old in frames_dir.glob("frame_*.png"):
            old.unlink()
    render = not args.no_render
    if render:
        import imageio.v2 as imageio
        frames_dir.mkdir(exist_ok=True)

    clip = {"start": args.clip_start, "frames": args.clip_frames, "stride": args.clip_stride,
            "recolor_legs": bool(args.recolor_legs)}
    bookend = ({"render_stride": args.render_stride, "start_n": args.start_n, "end_n": args.end_n}
               if args.frame_mode == "bookend" else None)
    telemetry = {"episodes": [], "frames": [], "env": env_name,
                 "source": "capture_xqc_rollout.py", "seed_index": args.seed_index,
                 "run_dir": str(run_dir), "series": {},
                 "frame_mode": args.frame_mode, "clip": clip, "bookend": bookend,
                 "rendered": render,
                 "leg_colors": None, "states_file": "states.npz",
                 "step_semantics": "step t = env steps since reset; frames, states rows and "
                                   "termination_step show the state after t steps"}
    all_states = []
    order = 0
    for ep in range(args.episodes):
        reset_seed = args.base_reset_seed + ep
        render_ep = render and (args.render_episodes is None or ep < args.render_episodes)
        frames, summary, series, states, leg_colors = rollout_single_seed(
            agent, num_seeds, env_name, args.seed_index, ep, reset_seed, horizon, plan,
            max_side=args.max_side, render=render_ep, recolor=args.recolor_legs,
            series_stride=args.render_stride)
        telemetry["episodes"].append(summary)
        telemetry["series"][str(ep)] = series
        telemetry["leg_colors"] = leg_colors
        all_states.append(states)
        for step, frame in frames:
            name = f"frame_{order:04d}_ep{ep}_step{step:04d}.png"
            imageio.imwrite(str(frames_dir / name), frame)
            telemetry["frames"].append({"index": order, "episode": ep, "step": int(step),
                                        "file": f"frames/{name}"})
            order += 1
        print(f"[capture] ep={ep} seed_index={args.seed_index} return={summary['return']:.1f} "
              f"steps={summary['steps']} terminated={summary['terminated']} "
              f"frames={summary['clip_source']}:{summary['frame_steps'][0]}..{summary['frame_steps'][-1]} "
              f"saved {len(frames)}", flush=True)

    merged = {key: np.concatenate([s[key] for s in all_states]) for key in all_states[0]}
    merged["foot_geom_names"] = np.asarray(telemetry["episodes"][0]["foot_geom_names"], dtype=str)
    tmp = out_dir / "states.tmp.npz"
    np.savez_compressed(tmp, **merged)
    os.replace(tmp, out_dir / "states.npz")
    _write_json(out_dir / "telemetry.json", telemetry)
    manifest = {
        "gene_id": out_dir.name,
        "env": env_name,
        "source": "capture_xqc_rollout.py",
        "run_dir": str(run_dir),
        "seed_index": args.seed_index,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "frame_mode": args.frame_mode,
        "clip": clip,
        "bookend": bookend,
        "rendered": render,
        "render_episodes": args.render_episodes,
        "num_frames": len(telemetry["frames"]),
        "frame_index": telemetry["frames"],
    }
    _write_json(out_dir / "manifest.json", manifest)
    print(f"[capture] wrote {len(telemetry['frames'])} frames + states.npz ({len(merged['step'])} "
          f"steps) + telemetry.json + manifest.json to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
