"""Capture a pool of fixed-camera clip windows from ONE trained XQC policy (race probe).

One deterministic 1000-step episode of one parallel seed is rolled out. At each
window start step, 16 frames (one every 2 env steps = 1.6 s) are rendered from a
FIXED, wide camera placed so the robot starts the window at the same spot on
screen (the same view for every clip), with no floor texture. For each window we
record the measured forward speed (torso displacement over the window), which is
the ground truth for the race question. Pairs are built later, from speeds only,
by scripts/video_vlm/build_race_pairs.py.

Output (--out-dir):
    windows.json              one record per window: window_id, start_step, speed, ...
    windows/<window_id>/frame_00.png ... frame_15.png

Usage (XQC venv, GPU node):
    python sota/XQC/capture_xqc_race_pool.py --run-dir RUN --seed-index 3 --out-dir OUT/policy_3

Plumbing check without a checkpoint (any machine with mujoco + gymnasium):
    python sota/XQC/capture_xqc_race_pool.py --test-random-policy --out-dir /tmp/race_test
"""
import argparse
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (str(HERE), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import race_clips as rc  # noqa: E402  (pure helpers, no xqc needed)


def _xpos(env, info):
    if isinstance(info, dict) and info.get("x_position") is not None:
        return float(info["x_position"])
    return float(env.unwrapped.data.qpos[0])


def apply_ground(env, mode: str) -> None:
    """Render-only change of the floor (physics and policies are unaffected).

    none    hide the floor geom completely (default for the race probe)
    flat    keep a plain, untextured floor
    checker leave the stock checker floor (enlarged so it never ends)"""
    import mujoco
    m = env.unwrapped.model
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if fid < 0 or mode == "checker":
        if mode == "checker":
            from capture_xqc_rollout import _extend_floor
            _extend_floor(env)
        return
    if mode == "none":
        m.geom_group[fid] = 3          # group 3 is not drawn by the default scene options
    elif mode == "flat":
        m.geom_matid[fid] = -1
        m.geom_rgba[fid] = np.array([0.85, 0.85, 0.85, 1.0])


def make_renderer(env, width, height):
    import mujoco
    m = env.unwrapped.model
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), int(width))
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), int(height))
    return mujoco.Renderer(m, height=int(height), width=int(width))


def render_fixed(renderer, env, center_x, distance, cam_z, azimuth=90.0, elevation=0.0):
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = [center_x, 0.0, cam_z]
    renderer.update_scene(env.unwrapped.data, camera=cam)
    return renderer.render().copy()


def rollout_windows(act_fn, env, reset_seed, starts, n_frames, stride, max_steps,
                    lane_w, lane_h, view_width_m, start_frac, cam_z, azimuth):
    """Roll one episode; return (windows, per-step x). act_fn(obs) -> action."""
    dt = float(env.unwrapped.dt)
    renderer = make_renderer(env, lane_w, lane_h)
    distance = rc.camera_distance(view_width_m, lane_w / lane_h)
    plan = rc.render_plan(starts, n_frames, stride)   # env step -> [(window index, frame k), ...]
    wins = [{"start_step": int(s), "frames": [], "xs": [], "xvel": [], "center_x": None}
            for s in starts]

    obs, info = env.reset(seed=reset_seed)
    x_all = []
    for step in range(max_steps):
        obs, reward, term, trunc, info = env.step(act_fn(obs))
        x = _xpos(env, info)
        x_all.append(x)
        for wi, k in plan.get(step, ()):
            w = wins[wi]
            if k == 0:
                w["center_x"] = rc.camera_center_x(x, view_width_m, start_frac)
            w["frames"].append(render_fixed(renderer, env, w["center_x"], distance, cam_z, azimuth))
            w["xs"].append(x)
            w["xvel"].append(float(info.get("x_velocity", 0.0)))
        if term or trunc:
            break
    renderer.close()

    out = []
    for wi, w in enumerate(wins):
        complete = len(w["frames"]) == n_frames
        rec = {"window_id": f"w{w['start_step']:04d}", "start_step": w["start_step"],
               "complete": complete, "n_frames": len(w["frames"]), "stride": stride, "dt": dt}
        if complete:
            rec.update({
                "speed": rc.window_speed(w["xs"][0], w["xs"][-1], n_frames, stride, dt),
                "mean_x_velocity": float(np.mean(w["xvel"])),
                "x_first": w["xs"][0], "x_last": w["xs"][-1],
                "center_x": w["center_x"], "view_width_m": view_width_m,
                "onscreen": rc.onscreen(w["xs"], w["center_x"], view_width_m),
            })
        out.append((rec, w["frames"]))
    return out, x_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", help="trained XQC run_dir (omit with --test-random-policy)")
    ap.add_argument("--seed-index", type=int, default=0)
    ap.add_argument("--env", default="HalfCheetah-v4")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-reset-seed", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--starts", default=",".join(map(str, rc.DEFAULT_STARTS)))
    ap.add_argument("--n-frames", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--lane-width", type=int, default=640)
    ap.add_argument("--lane-height", type=int, default=192)
    ap.add_argument("--view-width-m", type=float, default=20.0,
                    help="metres across the frame; same for every clip")
    ap.add_argument("--start-frac", type=float, default=0.08,
                    help="robot's screen position at the first frame (fraction from the left)")
    ap.add_argument("--cam-z", type=float, default=1.0)
    ap.add_argument("--azimuth", type=float, default=90.0)
    ap.add_argument("--ground", choices=("none", "flat", "checker"), default="none")
    ap.add_argument("--test-random-policy", action="store_true",
                    help="plumbing check: random actions on plain gymnasium, no checkpoint")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    out_dir = Path(args.out_dir)
    (out_dir / "windows").mkdir(parents=True, exist_ok=True)
    starts = [int(s) for s in args.starts.split(",") if s.strip() != ""]
    if max(starts) + (args.n_frames - 1) * args.stride >= args.max_steps:
        raise SystemExit("a window would run past max-steps")

    if args.test_random_policy:
        import gymnasium as gym
        env = gym.make(args.env)
        rng = np.random.default_rng(args.base_reset_seed)
        act_fn = lambda obs: rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
    else:
        if not args.run_dir:
            raise SystemExit("--run-dir is required unless --test-random-policy")
        from capture_xqc_rollout import build_agent_from_run_dir   # needs the XQC venv
        from llmge_descriptors import make_env
        agent, num_seeds = build_agent_from_run_dir(Path(args.run_dir), args.env)
        if not 0 <= args.seed_index < num_seeds:
            raise SystemExit(f"--seed-index {args.seed_index} out of range for num_seeds={num_seeds}")
        env = make_env(args.env, seed=args.base_reset_seed)

        def act_fn(obs):
            batch = np.broadcast_to(obs.astype(np.float32), (num_seeds, obs.shape[0])).copy()
            return np.asarray(np.asarray(agent.sample_actions(batch, temperature=0.0))[args.seed_index])

    apply_ground(env, args.ground)
    results, x_all = rollout_windows(
        act_fn, env, args.base_reset_seed, starts, args.n_frames, args.stride, args.max_steps,
        args.lane_width, args.lane_height, args.view_width_m, args.start_frac, args.cam_z,
        args.azimuth)
    env.close()

    records = []
    for rec, frames in results:
        if rec["complete"]:
            d = out_dir / "windows" / rec["window_id"]
            d.mkdir(parents=True, exist_ok=True)
            rec["frames"] = []
            for k, fr in enumerate(frames):
                name = f"frame_{k:02d}.png"
                imageio.imwrite(str(d / name), fr)
                rec["frames"].append(f"windows/{rec['window_id']}/{name}")
        records.append(rec)
    meta = {"seed_index": args.seed_index, "reset_seed": args.base_reset_seed, "env": args.env,
            "ground": args.ground, "view_width_m": args.view_width_m,
            "lane": [args.lane_width, args.lane_height], "start_frac": args.start_frac,
            "final_x": x_all[-1] if x_all else None, "windows": records}
    with open(out_dir / "windows.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    ok = [r for r in records if r["complete"]]
    if len(ok) != len(records):
        raise SystemExit(f"[race-pool] only {len(ok)}/{len(records)} windows complete (episode ended early?)")
    print(f"[race-pool] seed_index={args.seed_index}: {len(ok)}/{len(records)} windows; speeds m/s: "
          + " ".join(f"{r['speed']:.1f}{'' if r['onscreen'] else '(off-screen)'}" for r in ok),
          flush=True)


if __name__ == "__main__":
    main()
