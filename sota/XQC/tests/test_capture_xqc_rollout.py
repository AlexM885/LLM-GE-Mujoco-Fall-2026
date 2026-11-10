"""Tests for capture_xqc_rollout.py (the XQC rollout capture the VLM observer reads).

No GL here, so rendering is either skipped (--no-render) or faked: a wrapper's
render() returns an image whose pixels encode how many steps the env has taken,
which checks that every frame file is labelled with the step it shows.

The end-to-end tests load a real trained XQC actor. A tiny Walker2d-v5 run is
trained once (on CPU) into $XQC_CAPTURE_TEST_RUN_DIR (default: <tmp>/
xqc_capture_test_run) and reused while it holds config.json and actor.pkl.

Run from the repo root in the XQC venv:
    MUJOCO_GL=disable JAX_PLATFORMS=cpu python -m pytest sota/XQC/tests/test_capture_xqc_rollout.py -q
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import gymnasium as gym
import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, XQC_DIR)

import capture_xqc_rollout as cap  # noqa: E402

SCRIPT = os.path.join(XQC_DIR, "capture_xqc_rollout.py")
WALKER_DT = 0.008
SUMMARY_FIELDS = (
    "index", "seed", "return", "steps", "terminated", "termination_step", "distance",
    "mean_torso_z", "final_torso_z", "mean_pitch", "final_pitch", "mean_control_cost",
    "return_forward", "return_healthy", "return_ctrl", "foot_contact_0", "foot_contact_1",
    "foot_geom_names", "frame_steps", "clip_source",
)


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMGE_AUX")}
    env.update(MUJOCO_GL="disable", JAX_PLATFORMS="cpu")
    return env


# --------------------------------------------------------------------------- #
# Frame plan (pure)
# --------------------------------------------------------------------------- #
def test_clip_window_default():
    plan = cap.FramePlan()
    window = list(range(400, 400 + 24 * 6, 6))
    assert plan.window == window
    assert plan.select(1000) == (window, "window")
    assert plan.select(window[-1]) == (window, "window")  # completes on its last step


def test_clip_early_termination_keeps_last_frames_at_stride():
    plan = cap.FramePlan()
    steps, source = plan.select(235)
    assert source == "tail"
    assert len(steps) == 24 and steps[-1] == 232  # last grid step (400 mod 6) <= 235
    assert np.all(np.diff(steps) == 6)
    # Shorter than clip_frames grid steps: everything from the first grid step.
    assert plan.select(50) == ([4, 10, 16, 22, 28, 34, 40, 46], "tail")
    # Window started but not finished: the tail mixes pre-window and window steps.
    steps, source = plan.select(450)
    assert source == "tail" and steps[-1] == 448 and steps[0] == 448 - 23 * 6


def test_clip_episode_over_before_first_grid_step_keeps_final_frame():
    plan = cap.FramePlan(clip_start=400, clip_frames=24, clip_stride=10)  # grid 10, 20, ...
    assert plan.select(6) == ([6], "tail")
    assert plan.wants(6, done=True) and not plan.wants(6, done=False)
    assert plan.select(10) == ([10], "tail")
    assert not plan.wants(12, done=True)  # past the first grid step: grid only


def test_bookend_selection():
    plan = cap.FramePlan("bookend", render_stride=5, start_n=4, end_n=4)
    assert plan.select(1000) == ([1, 6, 11, 16, 981, 986, 991, 996], "bookend")
    # Short episode: head and tail overlap; no frame is kept twice.
    assert plan.select(12) == ([1, 6, 11], "bookend")
    assert cap.FramePlan("bookend", render_stride=5, start_n=2, end_n=0).select(1000)[0] == [1, 6]
    assert cap.FramePlan("bookend", render_stride=5, start_n=0, end_n=2).select(1000)[0] == [991, 996]


@pytest.mark.parametrize("plan", [
    cap.FramePlan(),
    cap.FramePlan(clip_start=7, clip_frames=4, clip_stride=3),
    cap.FramePlan(clip_start=30, clip_frames=5, clip_stride=10),
    cap.FramePlan("bookend", render_stride=5, start_n=4, end_n=4),
    cap.FramePlan("bookend", render_stride=3, start_n=0, end_n=3),
    cap.FramePlan("bookend", render_stride=7, start_n=2, end_n=0),
], ids=["clip-default", "clip-small", "clip-sparse", "bookend", "bookend-tail", "bookend-head"])
def test_online_buffers_always_hold_the_selection(plan):
    """What rollout_single_seed renders and buffers covers what select() keeps."""
    import collections
    end = plan.last_needed_step
    lengths = set(range(1, 80)) | set(range(80, 700, 11)) | {end - 1, end, end + 1}
    for steps in sorted(n for n in lengths if n >= 1):
        head, tail = [], collections.deque(maxlen=plan.tail_len)
        for t in range(1, steps + 1):
            if plan.wants(t, done=t == steps):
                if len(head) < plan.head_len:
                    head.append(t)
                tail.append(t)
        kept, _ = plan.select(steps)
        assert kept and kept == sorted(kept)
        assert set(kept) <= set(head) | set(tail), (steps, kept, head, list(tail))
        if plan.mode == "clip":
            assert len(kept) <= plan.clip_frames and kept[-1] <= steps


@pytest.mark.parametrize("kwargs", [
    dict(mode="movie"),
    dict(clip_start=0),
    dict(clip_frames=0),
    dict(clip_stride=0),
    dict(mode="bookend", render_stride=0),
    dict(mode="bookend", start_n=0, end_n=0),
])
def test_frame_plan_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        cap.FramePlan(**kwargs)


def test_main_rejects_clip_window_past_episode_end(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "disable")  # main() sets it for --no-render
    # The window (400..538) cannot complete within 300 steps: every episode
    # would silently fall back to its tail.
    with pytest.raises(ValueError, match="clip window ends at step 538"):
        cap.main(["--run-dir", str(tmp_path), "--seed-index", "0", "--env", "Walker2d-v5",
                  "--out-dir", str(tmp_path / "out"), "--max-steps", "300", "--no-render"])


# --------------------------------------------------------------------------- #
# Env helpers
# --------------------------------------------------------------------------- #
def test_recolor_legs_walker2d():
    env = gym.make("Walker2d-v5")
    model = env.unwrapped.model
    torso_before = model.geom_rgba[model.geom("torso_geom").id].copy()
    legend = cap.recolor_legs(env, "Walker2d-v5")
    assert legend == {"red": "left leg", "blue": "right leg"}
    env.reset(seed=0)  # the model is not reloaded on reset
    for name in ("thigh_left_geom", "leg_left_geom", "foot_left_geom"):
        assert np.allclose(model.geom_rgba[model.geom(name).id], cap.RGBA["red"])
    for name in ("thigh_geom", "leg_geom", "foot_geom"):
        assert np.allclose(model.geom_rgba[model.geom(name).id], cap.RGBA["blue"])
    assert np.allclose(model.geom_rgba[model.geom("torso_geom").id], torso_before)
    # No material would override the rgba.
    assert all(model.geom_matid[model.geom(n).id] == -1
               for _, _, names in cap.LEG_COLORS["Walker2d"] for n in names)
    env.close()


def test_recolor_legs_halfcheetah():
    env = gym.make("HalfCheetah-v4")
    model = env.unwrapped.model
    assert cap.recolor_legs(env, "HalfCheetah-v4") == {"blue": "back leg", "red": "front leg"}
    for name in ("bthigh", "bshin", "bfoot"):
        assert np.allclose(model.geom_rgba[model.geom(name).id], cap.RGBA["blue"])
    for name in ("fthigh", "fshin", "ffoot"):
        assert np.allclose(model.geom_rgba[model.geom(name).id], cap.RGBA["red"])
    env.close()


def test_recolor_legs_unknown_env_is_an_error():
    env = gym.make("Hopper-v4")
    with pytest.raises(ValueError, match="no leg mapping"):
        cap.recolor_legs(env, "Hopper-v4")
    env.close()


@pytest.mark.parametrize("env_id", ["Walker2d-v5", "HalfCheetah-v4"])
def test_torso_indices_are_rootz_and_rooty(env_id):
    env = gym.make(env_id)
    assert cap.torso_qpos_indices(env, env_id) == (1, 2)  # qpos[0] is rootx
    env.close()


def test_downscale_keeps_aspect_and_long_side():
    assert cap._downscale(np.zeros((480, 480, 3), np.uint8), 448).shape == (448, 448, 3)
    assert cap._downscale(np.zeros((480, 640, 3), np.uint8), 448).shape == (336, 448, 3)
    small = np.zeros((100, 120, 3), np.uint8)
    assert cap._downscale(small, 448) is small


# --------------------------------------------------------------------------- #
# Full capture with a fake renderer and a scripted agent (no GL, no training)
# --------------------------------------------------------------------------- #
class StepStampRender(gym.Wrapper):
    """render() -> a flat image with R, G = steps since reset // 256, % 256.

    Also records each render's step and the leg colours the model had then.
    """

    log = []

    def reset(self, **kwargs):
        self.t = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        self.t += 1
        return self.env.step(action)

    def render(self):
        model = self.env.unwrapped.model
        StepStampRender.log.append((self.t, model.geom_rgba.copy()))
        img = np.zeros((480, 480, 3), np.uint8)
        img[..., 0], img[..., 1] = self.t // 256, self.t % 256
        return img


class ConstantAgent:
    def __init__(self, value=0.0, act_dim=6):
        self.value, self.act_dim = value, act_dim

    def sample_actions(self, observations, temperature=1.0):
        return np.full((observations.shape[0], self.act_dim), self.value, np.float32)


@pytest.fixture
def fake_capture(monkeypatch, tmp_path):
    """Run cap.main in-process with StepStampRender envs and a ConstantAgent."""
    import llmge_descriptors
    from xqc.envs import envs as xqc_envs

    real_make_env = xqc_envs.make_env

    def make_env(*args, **kwargs):
        return StepStampRender(real_make_env(*args, **kwargs))

    monkeypatch.setattr(llmge_descriptors, "make_env", make_env)
    monkeypatch.setattr(xqc_envs, "make_env", make_env)
    monkeypatch.setenv("MUJOCO_GL", "disable")

    def run(env_id, *extra, action=0.0, out="out"):
        StepStampRender.log = []
        monkeypatch.setattr(cap, "build_agent_from_run_dir",
                            lambda run_dir, env_name: (ConstantAgent(action), 1))
        out_dir = tmp_path / out
        cap.main(["--run-dir", str(tmp_path), "--seed-index", "0", "--env", env_id,
                  "--out-dir", str(out_dir), "--episodes", "1", "--max-side", "64", *extra])
        with open(out_dir / "telemetry.json") as f:
            telemetry = json.load(f)
        with open(out_dir / "manifest.json") as f:
            manifest = json.load(f)
        return out_dir, telemetry, manifest

    return run


def _png_steps(out_dir, telemetry):
    import imageio.v2 as imageio
    steps = []
    for entry in telemetry["frames"]:
        img = imageio.imread(str(out_dir / entry["file"]))
        assert img.shape == (64, 64, 3)
        steps.append(int(img[..., 0].max()) * 256 + int(img[..., 1].max()))
    return steps


def test_fake_render_clip_window_halfcheetah(fake_capture):
    out_dir, tel, manifest = fake_capture(
        "HalfCheetah-v4", "--clip-start", "20", "--clip-frames", "5", "--clip-stride", "3",
        "--max-steps", "40", "--recolor-legs")
    ep = tel["episodes"][0]
    assert ep["steps"] == 40 and not ep["terminated"] and ep["clip_source"] == "window"
    assert ep["frame_steps"] == [20, 23, 26, 29, 32]
    assert [f["step"] for f in tel["frames"]] == [20, 23, 26, 29, 32]
    assert _png_steps(out_dir, tel) == [20, 23, 26, 29, 32]
    assert tel["frames"][0]["file"] == "frames/frame_0000_ep0_step0020.png"
    # Rendered only on the grid up to the window's end (2, 5, ..., 32).
    assert [t for t, _ in StepStampRender.log] == list(range(2, 33, 3))
    # The legs were already recoloured when the frames were drawn.
    env = gym.make("HalfCheetah-v4")
    bthigh = env.unwrapped.model.geom("bthigh").id
    env.close()
    assert all(np.allclose(rgba[bthigh], cap.RGBA["blue"]) for _, rgba in StepStampRender.log)
    assert tel["leg_colors"] == {"blue": "back leg", "red": "front leg"}
    assert tel["clip"] == {"start": 20, "frames": 5, "stride": 3, "recolor_legs": True}
    assert manifest["frame_mode"] == "clip" and manifest["clip"] == tel["clip"]
    assert manifest["num_frames"] == 5 and manifest["frame_index"] == tel["frames"]
    assert tel["rendered"] is True


def test_fake_render_every_episode_unless_render_episodes(fake_capture):
    clip = ("--clip-start", "20", "--clip-frames", "3", "--clip-stride", "3", "--max-steps", "30",
            "--episodes", "2")
    # Default: both episodes get their frames.
    out_dir, tel, manifest = fake_capture("HalfCheetah-v4", *clip)
    assert [(f["episode"], f["step"]) for f in tel["frames"]] == [
        (0, 20), (0, 23), (0, 26), (1, 20), (1, 23), (1, 26)]
    assert manifest["render_episodes"] is None and manifest["num_frames"] == 6
    # --render-episodes 1: frames for episode 0 only; states and summaries for both.
    out_dir, tel, manifest = fake_capture("HalfCheetah-v4", *clip, "--render-episodes", "1",
                                          out="first_only")
    assert [(f["episode"], f["step"]) for f in tel["frames"]] == [(0, 20), (0, 23), (0, 26)]
    assert _png_steps(out_dir, tel) == [20, 23, 26]
    assert len(list((out_dir / "frames").glob("*.png"))) == 3
    assert manifest["render_episodes"] == 1 and manifest["frame_index"] == tel["frames"]
    assert [ep["frame_steps"] for ep in tel["episodes"]] == [[20, 23, 26]] * 2
    assert max(t for t, _ in StepStampRender.log) == 26 and len(StepStampRender.log) == 9
    with np.load(out_dir / "states.npz") as states:
        assert np.bincount(states["episode"]).tolist() == [30, 30]


def test_fake_render_clip_tail_on_fall_walker2d(fake_capture):
    # Zero torque: the walker collapses and terminates long before step 400.
    out_dir, tel, _ = fake_capture("Walker2d-v5")
    ep = tel["episodes"][0]
    assert ep["terminated"] and ep["clip_source"] == "tail"
    expected, _ = cap.FramePlan().select(ep["steps"])
    assert ep["frame_steps"] == expected and expected[-1] > ep["steps"] - 6
    assert _png_steps(out_dir, tel) == expected
    assert ep["final_torso_z"] < 0.8 or abs(ep["final_pitch"]) > 1.0  # it fell


def test_fake_render_episode_shorter_than_first_grid_step(fake_capture):
    # Full negative torque ends the episode within a few steps.
    out_dir, tel, _ = fake_capture("Walker2d-v5", "--clip-start", "100", "--clip-frames", "3",
                                   "--clip-stride", "50", action=-1.0)  # grid 50, 100, ...
    ep = tel["episodes"][0]
    assert ep["terminated"] and ep["steps"] < 50
    assert ep["frame_steps"] == [ep["steps"]] and _png_steps(out_dir, tel) == [ep["steps"]]


def test_fake_render_bookend_and_stale_frames_are_cleared(fake_capture):
    out_dir, tel, _ = fake_capture("Walker2d-v5")
    clip_files = {f["file"] for f in tel["frames"]}
    out_dir, tel, manifest = fake_capture(
        "Walker2d-v5", "--frame-mode", "bookend", "--start-n", "3", "--end-n", "3")
    ep = tel["episodes"][0]
    expected, _ = cap.FramePlan("bookend", render_stride=5, start_n=3, end_n=3).select(ep["steps"])
    assert ep["frame_steps"] == expected and ep["clip_source"] == "bookend"
    assert _png_steps(out_dir, tel) == expected
    assert tel["frame_mode"] == manifest["frame_mode"] == "bookend"
    assert tel["bookend"] == {"render_stride": 5, "start_n": 3, "end_n": 3}
    on_disk = {"frames/" + p.name for p in (out_dir / "frames").glob("*.png")}
    assert on_disk == {f["file"] for f in tel["frames"]}
    assert clip_files and clip_files.isdisjoint(on_disk)  # the clip capture's frames are gone


# --------------------------------------------------------------------------- #
# End to end with a real trained XQC actor (--no-render)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def trained_run_dir():
    run_dir = os.environ.get("XQC_CAPTURE_TEST_RUN_DIR") or os.path.join(
        tempfile.gettempdir(), "xqc_capture_test_run")
    if not all(os.path.exists(os.path.join(run_dir, f)) for f in ("config.json", "actor.pkl")):
        subprocess.run(
            [sys.executable, "train_xqc.py", "env=Walker2d-v5", "seed=0", "num_seeds=1",
             "max_steps=1200", "start_training=600", "eval_interval=1200", "eval_episodes=1",
             f"run_dir={run_dir}", "checkpoint_interval=0", "save_replay_buffer=false",
             "final_descriptors=false", "resume=never", "final_checkpoint=false",
             "save_actor=true", "batch_size=32", "hydra.job.env_set.MUJOCO_GL=disable"],
            cwd=XQC_DIR, env=_clean_env(), check=True, timeout=3600,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return run_dir


def _capture(run_dir, out_dir, *extra):
    proc = subprocess.run(
        [sys.executable, SCRIPT, "--run-dir", run_dir, "--seed-index", "0",
         "--out-dir", str(out_dir), "--episodes", "2", "--no-render", *extra],
        env=_clean_env(), capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stderr[-3000:]
    with open(out_dir / "telemetry.json") as f:
        telemetry = json.load(f)
    with open(out_dir / "manifest.json") as f:
        manifest = json.load(f)
    return telemetry, manifest, dict(np.load(out_dir / "states.npz"))


@pytest.fixture(scope="module")
def real_capture(trained_run_dir, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("capture") / "gene"
    # No --env: the run's own env (Walker2d-v5) is used.
    return (out_dir,) + _capture(trained_run_dir, out_dir, "--recolor-legs")


def test_real_capture_layout(real_capture):
    out_dir, tel, manifest, states = real_capture
    assert not (out_dir / "frames").exists() and tel["frames"] == []
    assert tel["env"] == manifest["env"] == "Walker2d-v5"
    assert tel["rendered"] is False and manifest["num_frames"] == 0
    assert tel["frame_mode"] == manifest["frame_mode"] == "clip"
    assert tel["clip"] == manifest["clip"] == {"start": 400, "frames": 24, "stride": 6,
                                               "recolor_legs": True}
    assert tel["leg_colors"] == {"red": "left leg", "blue": "right leg"}
    assert len(tel["episodes"]) == 2 and set(tel["series"]) == {"0", "1"}
    for ep in tel["episodes"]:
        assert set(SUMMARY_FIELDS) <= set(ep)
        assert ep["foot_geom_names"] == ["foot_geom", "foot_left_geom"]
        assert ep["frame_steps"] == cap.FramePlan().select(ep["steps"])[0]
        assert ep["clip_source"] == ("window" if ep["steps"] >= 538 else "tail")


def test_real_capture_states_npz(real_capture):
    _, tel, _, states = real_capture
    n = sum(ep["steps"] for ep in tel["episodes"])
    assert states["obs"].shape == (n, 17) and states["obs"].dtype == np.float32
    assert states["action"].shape == (n, 6)
    assert states["foot_contact"].shape == (n, 2) and states["foot_contact"].dtype == np.uint8
    assert list(states["foot_geom_names"]) == ["foot_geom", "foot_left_geom"]
    for key in ("x_position", "x_velocity", "episode", "step", "reward", "reward_forward",
                "reward_ctrl", "reward_survive", "torso_z", "pitch", "terminated"):
        assert states[key].shape == (n,), key
    assert np.all(np.abs(states["action"]) <= 1.0)
    # Walker2d-v5's reward is exactly its three logged terms.
    assert np.allclose(states["reward"],
                       states["reward_forward"] + states["reward_survive"] + states["reward_ctrl"])
    assert np.all(states["reward_survive"][states["terminated"] == 0] == 1.0)


def test_real_capture_per_episode_consistency(real_capture):
    _, tel, _, states = real_capture
    for ep in tel["episodes"]:
        rows = states["episode"] == ep["index"]
        s = {k: v[rows] for k, v in states.items() if k != "foot_geom_names"}
        assert np.array_equal(s["step"], np.arange(1, ep["steps"] + 1))
        assert s["terminated"].sum() == int(ep["terminated"])
        if ep["terminated"]:
            assert s["terminated"][-1] == 1 and ep["termination_step"] == ep["steps"]
        # info's x_velocity is (x_after - x_before) / dt: positions and velocities agree.
        assert np.allclose(np.diff(s["x_position"]), s["x_velocity"][1:] * WALKER_DT, atol=1e-9)
        start_x = s["x_position"][0] - s["x_velocity"][0] * WALKER_DT
        assert ep["distance"] == pytest.approx(s["x_position"][-1] - start_x, abs=1e-9)
        # Height and pitch are qpos[1] and qpos[2], i.e. obs[0] and obs[1] on Walker2d.
        assert np.allclose(s["torso_z"], s["obs"][:, 0], atol=1e-5)
        assert np.allclose(s["pitch"], s["obs"][:, 1], atol=1e-5)
        assert s["torso_z"][0] == pytest.approx(1.25, abs=0.05)
        # Every step before the last is healthy (0.8 < z < 2, |pitch| < 1); a
        # terminating step is not: the semantics the env itself enforces.
        alive = slice(0, -1) if ep["terminated"] else slice(None)
        assert np.all((s["torso_z"][alive] > 0.8) & (s["torso_z"][alive] < 2.0))
        assert np.all(np.abs(s["pitch"][alive]) < 1.0)
        if ep["terminated"]:
            assert not (0.8 < s["torso_z"][-1] < 2.0 and abs(s["pitch"][-1]) < 1.0)
        assert ep["return"] == pytest.approx(s["reward"].sum())
        assert ep["return_forward"] == pytest.approx(s["reward_forward"].sum())
        assert ep["return_healthy"] == pytest.approx(s["reward_survive"].sum())
        assert ep["return_ctrl"] == pytest.approx(s["reward_ctrl"].sum())
        assert ep["mean_control_cost"] == pytest.approx(-s["reward_ctrl"].mean())
        assert ep["mean_torso_z"] == pytest.approx(s["torso_z"].mean())
        assert ep["final_torso_z"] == pytest.approx(s["torso_z"][-1])
        assert ep["mean_pitch"] == pytest.approx(s["pitch"].mean())
        assert ep["final_pitch"] == pytest.approx(s["pitch"][-1])
        for i in range(2):
            assert ep[f"foot_contact_{i}"] == pytest.approx(s["foot_contact"][:, i].mean())
        series = tel["series"][str(ep["index"])]
        assert [r["step"] for r in series] == list(range(1, ep["steps"] + 1, 5))


def test_real_capture_bookend_mode(trained_run_dir, tmp_path):
    tel, manifest, states = _capture(trained_run_dir, tmp_path / "gene", "--env", "Walker2d-v5",
                                     "--frame-mode", "bookend")
    assert tel["frame_mode"] == manifest["frame_mode"] == "bookend"
    assert len(states["step"]) == sum(ep["steps"] for ep in tel["episodes"])
    plan = cap.FramePlan("bookend", render_stride=5, start_n=4, end_n=4)
    for ep in tel["episodes"]:
        assert ep["frame_steps"] == plan.select(ep["steps"])[0]


def test_env_mismatch_with_run_is_an_error(trained_run_dir):
    # HalfCheetah has Walker2d's obs/action sizes: rolling out would not crash.
    with pytest.raises(ValueError, match="trained on Walker2d-v5"):
        cap.build_agent_from_run_dir(trained_run_dir, "HalfCheetah-v4")
