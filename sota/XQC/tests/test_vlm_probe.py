"""Tests for the VLM perception probe: src/vlm_probe.py (mock backend and fake HF
glue), scripts/multiaux/analyze_probe.py, select_probe_genes.py, probe_vlm.sbatch
and capture.sbatch's probe settings. No torch, transformers, PIL or GPU.

    MUJOCO_GL=disable JAX_PLATFORMS=cpu python -m pytest sota/XQC/tests/test_vlm_probe.py -q
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(XQC_DIR))
SCRIPTS = os.path.join(REPO, "scripts", "multiaux")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


vp = _load("vlm_probe", os.path.join(REPO, "src", "vlm_probe.py"))
al = vp.al
ap = _load("analyze_probe", os.path.join(SCRIPTS, "analyze_probe.py"))
spg = _load("select_probe_genes", os.path.join(SCRIPTS, "select_probe_genes.py"))

VIDEO_MODEL = "llava-hf/LLaVA-NeXT-Video-7B-32K-hf"
IMAGE_MODEL = "google/gemma-3-27b-it"
FRAME_W, FRAME_H = 8, 6
LEGS = {"red": "left leg", "blue": "right leg"}


# --------------------------------------------------------------------------- #
# Fake capture root: three usable clips with known answers, one short clip, one
# gene without a capture. Inside each clip's window the states say one thing,
# outside it the opposite, so any leak of outside rows flips an answer.
# --------------------------------------------------------------------------- #
def _base_states(n):
    t = np.arange(1, n + 1)
    obs = np.zeros((n, 17), np.float32)
    obs[:, 0] = 1.2
    obs[:, 2] = 0.5 * np.sin(2 * np.pi * t / 40)
    return t, obs, np.zeros(n), np.ones((n, 2), np.uint8), np.zeros(n, np.uint8)


def _runner():
    t, obs, vx, contact, term = _base_states(600)
    inside = (t >= 400) & (t <= 520)
    obs[:, 5] = np.where(inside, -obs[:, 2], obs[:, 2])      # alternate inside, together outside
    vx[:] = np.where(inside, 4.0, 0.1)                       # fast inside
    contact[inside & (t % 16 == 8)] = 0                      # airborne on frame steps 408, 424, ...
    obs[:, 1] = np.where(inside, -0.5, 0.5)                  # backward lean inside
    return t, obs, vx, contact, term


def _hopper():
    t, obs, vx, contact, term = _base_states(560)
    inside = (t >= 400) & (t <= 520)
    obs[:, 5] = np.where(inside, obs[:, 2], -obs[:, 2])      # together inside
    vx[:] = np.where(inside, 1.5, 9.0)                       # moderate inside
    contact[~inside] = 0                                     # flight outside the window ...
    contact[inside & (t % 8 == 4)] = 0                       # ... and between frames: not shown
    obs[:, 1] = np.where(inside, 0.05, -0.9)                 # upright inside
    term[-1] = 1                                             # falls at 560: after the window
    return t, obs, vx, contact, term


def _faller():
    t, obs, vx, contact, term = _base_states(378)
    inside = (t >= 256) & (t <= 376)
    obs[:, 2] = np.sin(2 * np.pi * t / 121)
    obs[:, 5] = np.where(inside, np.cos(2 * np.pi * t / 121), obs[:, 2])  # uncorrelated inside
    vx[:] = np.where(inside, 0.2, 5.0)                       # slow inside
    contact[:] = [1, 0]
    obs[:, 1] = np.where(inside, 0.5, -0.5)                  # forward lean inside
    term[-1] = 1                                             # falls at 378, right after the last frame
    return t, obs, vx, contact, term


def _short():
    t, obs, vx, contact, term = _base_states(25)
    term[-1] = 1
    return t, obs, vx, contact, term


#: gene -> (states builder, frame steps, return, clip source)
CAPTURES = {
    "gene_run_8642": (_runner, list(range(400, 521, 8)), 7187.3, "window"),
    "gene_hop_9753": (_hopper, list(range(400, 521, 8)), 4210.9, "window"),
    "gene_fall_3141": (_faller, list(range(256, 377, 8)), 550.2, "tail"),
    "gene_short_2718": (_short, [8, 16, 24], 33.4, "tail"),
}
GENES = list(CAPTURES) + ["gene_missing_1111"]
EXPECTED = {
    "gene_run_8642/ep0": {"alternation": "alternate", "speed": "fast", "flight": "yes", "fall": "no",
                          "lean": "backward"},
    "gene_hop_9753/ep0": {"alternation": "together", "speed": "moderate", "flight": "no", "fall": "no",
                          "lean": "upright"},
    "gene_fall_3141/ep0": {"alternation": None, "speed": "slow", "flight": "no", "fall": "yes",
                           "lean": "forward"},
}


def make_capture_root(root):
    for g, (gene, (builder, steps, ret, source)) in enumerate(CAPTURES.items()):
        d = os.path.join(root, gene)
        os.makedirs(os.path.join(d, "frames"))
        t, obs, vx, contact, term = builder()
        entries = []
        for i, step in enumerate(steps):
            name = f"frames/frame_{i:04d}_ep0_step{step:04d}.png"
            with open(os.path.join(d, name), "wb") as fh:
                fh.write(al.png_bytes(FRAME_W, FRAME_H, (30 + 50 * g, 10 + 12 * i, 200)))
            entries.append({"index": i, "episode": 0, "step": step, "file": name})
        n = len(t)
        terminated = bool(term.any())
        telemetry = {
            "env": "Walker2d-v5", "source": "capture_xqc_rollout.py", "seed_index": 0,
            "run_dir": f"/runs/{gene}", "frames": entries, "leg_colors": LEGS,
            "frame_mode": "clip", "clip": {"start": 400, "frames": 16, "stride": 8, "recolor_legs": True},
            "episodes": [{"index": 0, "seed": 1000, "return": ret, "steps": n, "terminated": terminated,
                          "termination_step": n if terminated else None, "frame_steps": steps,
                          "clip_source": source, "dt": 0.008, "mean_pitch": float(obs[:, 1].mean())}],
        }
        with open(os.path.join(d, "telemetry.json"), "w") as fh:
            json.dump(telemetry, fh)
        with open(os.path.join(d, "manifest.json"), "w") as fh:
            json.dump({"gene_id": gene}, fh)
        np.savez(os.path.join(d, "states.npz"), obs=obs, step=t.astype(np.int32),
                 episode=np.zeros(n, np.int32), x_velocity=vx, x_position=np.cumsum(vx) * 0.008,
                 foot_contact=contact, terminated=term, pitch=obs[:, 1].astype(float),
                 torso_z=obs[:, 0].astype(float),
                 foot_geom_names=np.asarray(["foot_geom", "foot_left_geom"], dtype=str))
    return root


def write_genes(path):
    with open(path, "w") as fh:
        fh.write("# probe genes\n")
        for gene in GENES:
            fh.write(f"{gene} probe /runs/{gene}\n")
    return path


def cli(root, genes, out, model=IMAGE_MODEL, fmt="images", extra=()):
    return ["--capture-root", str(root), "--genes-file", str(genes), "--model-id", model,
            "--input-format", fmt, "--conditions", "real,shuffled,blank", "--questions", "all",
            "--seed", "0", "--backend", "mock", "--out", str(out)] + list(extra)


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _run(tmp, fmt, model):
    root = make_capture_root(str(tmp / "captures"))
    genes = write_genes(tmp / "genes.txt")
    out = tmp / "probe" / "out.jsonl"
    created = []
    original = vp.MockBackend.__init__

    def init(self, input_format):
        original(self, input_format)
        created.append(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vp.MockBackend, "__init__", init)
        rc = vp.main(cli(root, genes, out, model=model, fmt=fmt))
    with open(vp.meta_path(str(out))) as fh:
        meta = json.load(fh)
    return {"rc": rc, "root": root, "out": out, "records": read_jsonl(out), "meta": meta,
            "backend": created[0]}


@pytest.fixture(scope="module")
def image_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("probe_img"), "images", IMAGE_MODEL)


@pytest.fixture(scope="module")
def video_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("probe_vid"), "auto", VIDEO_MODEL)


# --------------------------------------------------------------------------- #
# Ground truth
# --------------------------------------------------------------------------- #
def test_alternation_sign():
    t = np.arange(200)
    thigh = np.sin(2 * np.pi * t / 40)
    obs = np.zeros((200, 17))
    obs[:, 2], obs[:, 5] = thigh, -thigh
    key, values = vp.gt_alternation(obs)
    assert key == "alternate" and values["corr"] < -0.99
    obs[:, 5] = 0.7 * thigh
    assert vp.gt_alternation(obs)[0] == "together"
    obs[:, 5] = np.cos(2 * np.pi * t / 40)
    key, values = vp.gt_alternation(obs)
    assert key is None and abs(values["corr"]) <= 0.2 and "ambiguous" in values["reason"]
    obs[:, 5] = 0.3
    assert vp.gt_alternation(obs)[0] is None
    assert vp.gt_alternation(obs[:2])[0] is None
    # Standing still: tiny, perfectly anti-correlated jitter is no visible swing.
    obs[:, 2], obs[:, 5] = 0.02 * thigh, -0.02 * thigh
    key, values = vp.gt_alternation(obs)
    assert key is None and values["swing_right"] < vp.ALTERNATION_MIN_SWING and "no visible" in values["reason"]
    obs[:, 2], obs[:, 5] = thigh, -0.05 * thigh                      # one leg held still
    assert vp.gt_alternation(obs)[0] is None


@pytest.mark.parametrize("v, key", [(0.0, "slow"), (0.49, "slow"), (0.5, "moderate"), (2.5, "moderate"),
                                    (2.51, "fast"), (-0.49, "slow"), (-0.5, None), (-1.0, None), (7.0, "fast")])
def test_speed_bins(v, key):
    assert vp.gt_speed(np.full(10, v))[0] == key
    assert vp.gt_speed(np.full(10, v))[1]["mean_x_velocity"] == pytest.approx(v)
    if key is None:
        assert "backward" in vp.gt_speed(np.full(10, v))[1]["reason"]


def test_flight_and_fall():
    assert vp.gt_flight(np.array([[1, 0], [0, 1], [1, 1]]))[0] == "no"
    key, values = vp.gt_flight(np.array([[1, 0], [0, 0], [0, 0], [0, 1]]))
    assert key == "yes" and values["airborne_steps"] == 2 and values["n_steps"] == 4
    # Only shown rows count: airborne between frames is invisible.
    contact = np.array([[1, 0], [0, 0], [0, 0], [0, 1]])
    key, values = vp.gt_flight(contact, [True, False, False, True])
    assert key == "no" and values["airborne_steps"] == 2 and values["airborne_frames"] == 0
    key, values = vp.gt_flight(contact, [False, True, False, True])
    assert key == "yes" and values["airborne_frames"] == 1 and values["n_frames"] == 2
    with pytest.raises(vp.ProbeError, match="mask"):
        vp.gt_flight(contact, [True, False])
    assert vp.gt_fall(None, 400, 520, 8)[0] == "no"
    assert vp.gt_fall(378, 256, 376, 8)[0] == "yes"       # right after the last frame
    assert vp.gt_fall(376, 256, 376, 8)[0] == "yes"       # on the last frame
    assert vp.gt_fall(528, 400, 520, 8)[0] == "yes"       # by the next frame step
    assert vp.gt_fall(529, 400, 520, 8)[0] == "no"
    assert vp.gt_fall(900, 400, 520, 8)[0] == "no"


def test_lean_sign():
    assert vp.PITCH_FORWARD_SIGN == 1.0
    assert vp.gt_lean(np.full(5, -0.66))[0] == "backward"   # the top Stage 1 parents
    assert vp.gt_lean(np.full(5, 0.5))[0] == "forward"
    assert vp.gt_lean(np.array([0.25, -0.25]))[0] == "upright"
    assert vp.gt_lean(np.full(5, 0.26))[0] == "forward"
    lean = dict(vp.QUESTIONS["lean"].options)
    assert "right of the image" in lean["forward"] and "left of the image" in lean["backward"]


def test_pitch_sign_matches_mujoco_and_the_camera():
    """Positive rooty tilts the torso top toward +x, and +x is the image's right."""
    mujoco = pytest.importorskip("mujoco")
    gym = pytest.importorskip("gymnasium")
    xml = os.path.join(os.path.dirname(gym.__file__), "envs", "mujoco", "assets", "walker2d_v5.xml")
    if not os.path.isfile(xml):
        pytest.skip("no walker2d_v5.xml in this gymnasium")
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    rooty = model.joint("rooty").qposadr[0]
    geom = model.geom("torso_geom").id
    tops = {}
    for pitch in (-0.66, 0.66):
        mujoco.mj_resetData(model, data)
        data.qpos[rooty] = pitch
        mujoco.mj_forward(model, data)
        tops[pitch] = float(data.geom_xmat[geom].reshape(3, 3)[0, 2])   # x of the capsule's +z axis
    assert tops[0.66] > 0.5 and tops[-0.66] < -0.5
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    # The robot's front is +x: each foot capsule reaches from the ankle toward +x.
    for foot, joint in (("foot_geom", "foot_joint"), ("foot_left_geom", "foot_left_joint")):
        assert data.geom_xpos[model.geom(foot).id][0] > data.xanchor[model.joint(joint).id][0] + 0.05
    # The frames come from env.render() with gymnasium's default camera, which is
    # the model's "track" camera (MujocoRenderer picks camera_name "track").
    cam = model.camera("track")
    assert model.cam_mode[cam.id] == mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    xmat = data.cam_xmat[cam.id].reshape(3, 3)
    np.testing.assert_allclose(xmat[:, 0], (1, 0, 0), atol=1e-9)   # image right = world +x
    np.testing.assert_allclose(xmat[:, 1], (0, 0, 1), atol=1e-9)   # image up = world +z
    try:
        env = gym.make("Walker2d-v5")
    except Exception as exc:  # pylint: disable=broad-except
        pytest.skip(f"cannot build Walker2d-v5 here ({exc})")
    try:
        renderer = env.unwrapped.mujoco_renderer
        assert renderer.camera_id == cam.id
        env.reset(seed=0)
        obs = env.unwrapped._get_obs()  # pylint: disable=protected-access
        assert obs[1] == env.unwrapped.data.qpos[model.joint("rooty").qposadr[0]]   # obs[1] is rooty
    finally:
        env.close()


def test_ground_truth_uses_only_the_clip_window(tmp_path):
    root = make_capture_root(str(tmp_path / "c"))
    clips, skipped = vp.load_clips(root, [(g, "probe") for g in GENES], "Walker2d-v5", 16)
    assert [c.clip_id for c in clips] == list(EXPECTED)
    for clip in clips:
        for q, want in EXPECTED[clip.clip_id].items():
            assert clip.truth[q][0] == want, (clip.clip_id, q, clip.truth[q])
            assert clip.truth[q][1]["first_step"] == min(clip.steps)
            assert clip.truth[q][1]["last_step"] == max(clip.steps)
            assert clip.truth[q][1]["n_rows"] == max(clip.steps) - min(clip.steps) + 1
    # The same states over the whole episode would give other answers.
    t, obs, vx, contact, term = _runner()
    assert vp.gt_speed(vx)[0] != "fast" or vp.gt_lean(obs[:, 1])[0] != "backward"
    reasons = {s.get("clip_id", s["gene_id"]): s["reason"] for s in skipped}
    assert "3 frames < --min-frames 16" in reasons["gene_short_2718/ep0"]
    assert "no complete capture" in reasons["gene_missing_1111"]
    fall = clips[2].truth["fall"][1]
    assert fall["termination_step"] == 378 and fall["clip_source"] == "tail"
    # Flight counts the shown frames only: the hopper is airborne between frames.
    hop = clips[1].truth["flight"][1]
    assert hop["airborne_steps"] == 15 and hop["airborne_frames"] == 0 and hop["n_frames"] == 16
    run = clips[0].truth["flight"][1]
    assert run["airborne_frames"] == 8 and run["airborne_steps"] == 8


def test_frame_steps_need_state_rows(tmp_path):
    root = make_capture_root(str(tmp_path / "c"))
    path = os.path.join(root, "gene_run_8642", "states.npz")
    with np.load(path) as data:
        states = {k: data[k] for k in data.files}
    keep = states["step"] != 456                            # drop a frame step's row
    np.savez(path, **{k: (v[keep] if k != "foot_geom_names" else v) for k, v in states.items()})
    with pytest.raises(vp.ProbeError, match=r"no row for frame steps \[456\]"):
        vp.load_clips(root, [("gene_run_8642", "probe")], "Walker2d-v5", 16)


def test_states_and_telemetry_must_agree(tmp_path):
    root = make_capture_root(str(tmp_path / "c"))
    path = os.path.join(root, "gene_hop_9753", "telemetry.json")
    with open(path) as fh:
        tel = json.load(fh)
    tel["episodes"][0]["termination_step"] = 555
    with open(path, "w") as fh:
        json.dump(tel, fh)
    with pytest.raises(vp.ProbeError, match="termination step 555"):
        vp.load_clips(root, [("gene_hop_9753", "probe")], "Walker2d-v5", 16)
    with pytest.raises(vp.ProbeError, match="HalfCheetah"):
        vp.load_clips(root, [("gene_run_8642", "probe")], "HalfCheetah-v5", 16)


def test_read_genes_file(tmp_path):
    p = tmp_path / "g.txt"
    p.write_text("# c\n\ng1 probe /x\ng2 top /y extra\ng3\n")
    assert vp.read_genes_file(str(p)) == [("g1", "probe"), ("g2", "top"), ("g3", "probe")]
    p.write_text("g1 probe /x\ng1 probe /x\n")
    with pytest.raises(vp.ProbeError, match="twice"):
        vp.read_genes_file(str(p))
    p.write_text("../etc probe /x\n")
    with pytest.raises(vp.ProbeError, match="unsafe"):
        vp.read_genes_file(str(p))


# --------------------------------------------------------------------------- #
# Options, permutations, blank frames, prompts
# --------------------------------------------------------------------------- #
def test_option_shuffling_is_deterministic_and_recorded(image_run):
    orders = {vp.option_order(0, f"clip{i}", "speed", 3)[0] for i in range(30)}
    assert len(orders) == 3                                    # varies across clips
    assert vp.option_order(0, "c", "speed", 3) == vp.option_order(0, "c", "speed", 3)
    by_cq = {}
    for r in image_run["records"]:
        q = vp.QUESTIONS[r["question"]]
        canon = dict(q.options)
        assert sorted(r["option_keys"]) == sorted(canon)
        assert r["options"] == [canon[k] for k in r["option_keys"]]
        assert r["option_keys"] == [q.options[i][0] for i in
                                    vp.option_order(0, r["clip_id"], r["question"], len(q.options))]
        assert r["option_keys"][vp.LETTERS.index(r["correct_letter"])] == r["correct_key"]
        assert r["ground_truth"]["key"] == r["correct_key"] == EXPECTED[r["clip_id"]][r["question"]]
        for j, text in enumerate(r["options"]):
            assert f"\n{vp.LETTERS[j]}. {text}\n" in r["prompt_after"]
        by_cq.setdefault((r["clip_id"], r["question"]), set()).add(
            (tuple(r["option_keys"]), r["prompt_before"], r["prompt_after"], r["prompt_sha256"]))
    # Same options and byte-identical text in real, shuffled and blank.
    assert all(len(v) == 1 for v in by_cq.values())


def test_shuffled_permutation_is_never_identity_and_recorded(image_run):
    for n in range(2, 20):
        for clip in ("a", "b", "c"):
            order = vp.frame_order(0, clip, n)
            assert sorted(order) == list(range(n)) and order != list(range(n))
    real = {r["clip_id"]: r["frames_shown"] for r in image_run["records"] if r["condition"] == "real"}
    orders = {}
    for r in image_run["records"]:
        if r["condition"] == "real":
            assert r["frame_order"] == list(range(r["n_frames"]))
        elif r["condition"] == "shuffled":
            order = r["frame_order"]
            assert order != list(range(len(order))) and sorted(order) == list(range(len(order)))
            assert r["frames_shown"] == [real[r["clip_id"]][i] for i in order]
            orders.setdefault(r["clip_id"], set()).add(tuple(order))
    assert all(len(v) == 1 for v in orders.values())          # one permutation per clip


def test_blank_frames_are_black(image_run, video_run):
    blank = [r for r in image_run["records"] if r["condition"] == "blank"]
    assert blank and all(r["blank"] and r["frame_order"] is None for r in blank)
    files = {f for r in blank for f in r["frames_shown"]}
    assert files == {os.path.join("blank_frames", f"black_{FRAME_W}x{FRAME_H}.png")}
    path = os.path.join(os.path.dirname(image_run["out"]), files.pop())
    assert not al.png_decode(path).any() and al.png_size(path) == (FRAME_W, FRAME_H)
    assert all(len(r["frames_shown"]) == 16 for r in blank)
    shapes = {tuple(q["video_shape"]) for q in video_run["backend"].requests}
    assert shapes == {(16, FRAME_H, FRAME_W, 3)}


def test_prompt_leaks_nothing(image_run, video_run):
    for run, label in ((image_run, "Frames 1-16 in time order:"),
                       (video_run, "Video of 16 frames in time order:")):
        befores = set()
        for r in run["records"]:
            text = r["system_prompt"] + r["prompt_before"] + r["prompt_after"]
            for gene, (_, steps, ret, _) in CAPTURES.items():
                assert gene not in text and str(int(ret)) not in text
                assert not any(re.search(rf"(?<!\d){s}(?!\d)", text) for s in steps if s != 16)
            assert set(re.findall(r"\d+", text)) <= {"1", "16"}, text
            low = text.lower()
            for word in ("return", "fitness", "reward", "telemetry", "step", "gene", "episode",
                         "parent", "group", "velocity", "m/s"):
                assert not re.search(rf"\b{word}", low), word
            assert r["prompt_before"].endswith(label + "\n")
            assert "the left leg is red; the right leg is blue" in r["prompt_before"]
            assert "faces the right side of the image" in r["prompt_before"]
            befores.add(r["prompt_before"])
        assert len(befores) == 1                               # nothing clip-specific before the frames


def test_one_clip_per_prompt(image_run, video_run):
    clip_frames = {r["clip_id"]: r["frames_shown"] for r in image_run["records"] if r["condition"] == "real"}
    requests = image_run["backend"].requests
    assert len(requests) == len(image_run["records"])
    for req, r in zip(requests, image_run["records"]):
        assert req["n_images"] == r["n_frames"] == len(req["frames"])
        shown = [os.path.relpath(p, image_run["root"]) if r["condition"] != "blank"
                 else os.path.relpath(p, os.path.dirname(image_run["out"])) for p in req["frames"]]
        assert shown == r["frames_shown"]
        if r["condition"] != "blank":
            assert sorted(shown) == sorted(clip_frames[r["clip_id"]])
            assert {s.split("/")[0] for s in shown} == {r["gene_id"]}
    for req in video_run["backend"].requests:
        assert req["n_videos"] == 1 and req["video_tokens_in_prompt"] == 1


def test_image_messages_layout():
    req = vp.Request(system="S", before="B\nL\n", label="L", after="Q", frames=["a", "b"],
                     frame_size=(8, 6), n_options=2, seed=1)
    messages = vp.image_messages(req)
    vp.check_image_messages(messages, 2)
    assert [i["type"] for i in messages[1]["content"]] == ["text", "image", "image", "text"]
    with pytest.raises(vp.ProbeError, match="layout"):
        vp.check_image_messages(messages, 3)
    bad = copy.deepcopy(messages)
    bad[1]["content"][-1]["text"] = "Q <image>"
    with pytest.raises(vp.ProbeError, match="literal token"):
        vp.check_image_messages(bad, 2)


@pytest.mark.parametrize("reply, letter", [
    ("B", "B"), (" b ", "B"), ("**C**", "C"), ("(A)", "A"), ("<B>", "B"), ("B.", "B"), ("B. Moderate", "B"),
    ("B) fast", "B"), ("B \nbecause the floor moves", "B"), ("C\n\nThe floor moves a lot.", "C"),
    ("The answer is B.", "B"), ("The answer is B", "B"), ("Answer: A", "A"), ("answer: c", "C"),
    ("**Answer:** C", "C"), ("Option C", "C"), ("I'd go with B.", "B"), ("The robot is moving fast.", "C"),
    ("Moderate speed", "B"),
    # Flagged instead of guessed: negated, two options, or no option at all.
    ("The robot is not moving fast", None), ("Moderately fast", None), ("It is not fast, it is moderate", None),
    ("A or B", None), ("A robot that walks", None), ("the answer is a robot", None),
    ("D", None), ("", None), ("I am not sure", None), ("Slow", None)])
def test_parse_letter(reply, letter):
    options = ["Not moving or very slow", "Moderate", "Fast"]
    assert vp.parse_letter(reply, options)[0] == letter


def test_parse_letter_yes_no_by_text():
    assert vp.parse_letter("No, it does not fall.", ["Yes", "No"]) == ("B", "option text")
    assert vp.parse_letter("Yes.", ["Yes", "No"]) == ("A", "option text")
    assert vp.parse_letter("Yes and no", ["Yes", "No"])[0] is None
    assert vp.parse_letter("It does not fall.", ["Yes", "No"]) == (None, "unparsed")
    assert vp.parse_letter("Yes, B", ["Yes", "No"])[0] is None              # text and letter disagree
    assert vp.parse_letter("Yes, A", ["Yes", "No"]) == ("A", "option text")
    assert vp.parse_letter(None, ["Yes", "No"]) == (None, "no reply")
    lean = [text for _, text in vp.QUESTIONS["lean"].options]
    assert vp.parse_letter("Leaning backward", lean) == ("C", "option text")


# --------------------------------------------------------------------------- #
# CLI end to end (mock)
# --------------------------------------------------------------------------- #
def test_mock_cli_end_to_end_images(image_run):
    assert image_run["rc"] == 0
    records = image_run["records"]
    # 3 clips x 3 conditions x 5 questions, minus the faller's ambiguous alternation.
    assert len(records) == 3 * 3 * 5 - 3
    keys = {(r["clip_id"], r["condition"], r["question"]) for r in records}
    assert len(keys) == len(records)
    assert not any(r["clip_id"] == "gene_fall_3141/ep0" and r["question"] == "alternation" for r in records)
    assert all(r["schema"] == vp.SCHEMA and r["input_format"] == "images" and r["error"] is None
               and r["parsed_letter"] in ("A", "B", "C") and r["raw_answer"] == r["parsed_letter"]
               and r["correct"] == (r["parsed_letter"] == r["correct_letter"]) for r in records)
    kinds = {q: {r["kind"] for r in records if r["question"] == q} for q in vp.QUESTION_IDS}
    assert kinds == {"alternation": {"motion"}, "speed": {"motion"}, "flight": {"static"}, "fall": {"event"},
                     "lean": {"static"}}
    assert {q: tuple(qs) for q, qs in ap.KINDS.items()} == {
        k: tuple(q for q in vp.QUESTION_IDS if vp.QUESTIONS[q].kind == k) for k in ap.KINDS}
    meta = image_run["meta"]
    assert meta["complete"] and meta["input_format"] == "images" and meta["counts"]["answered"] == len(records)
    assert [d["clip_id"] for d in meta["dropped"]] == ["gene_fall_3141/ep0"]
    assert {s.get("clip_id", s["gene_id"]) for s in meta["skipped"]} == {"gene_short_2718/ep0",
                                                                         "gene_missing_1111"}
    assert meta["thresholds"]["pitch_forward_sign"] == 1.0
    assert not os.path.exists(str(image_run["out"]) + ".partial")
    # Deterministic: a second run answers identically.
    out2 = image_run["out"].parent / "again.jsonl"
    genes = image_run["out"].parent.parent / "genes.txt"
    assert vp.main(cli(image_run["root"], genes, out2)) == 0
    assert read_jsonl(out2) == records


def test_mock_cli_end_to_end_video(video_run):
    assert video_run["rc"] == 0 and video_run["meta"]["input_format"] == "video"
    assert "auto" in video_run["meta"]["input_format_reason"]
    records = video_run["records"]
    assert len(records) == 42 and all(r["input_format"] == "video" for r in records)
    assert all(r["request"]["n_videos"] == 1 for r in records)


def test_cli_refusals(tmp_path, image_run):
    genes = image_run["out"].parent.parent / "genes.txt"
    with pytest.raises(SystemExit):
        vp.main(cli(image_run["root"], genes, image_run["out"]))          # exists
    with pytest.raises(SystemExit):
        vp.main(cli(image_run["root"], genes, tmp_path / "x.jsonl", extra=["--conditions", "real,video"]))
    with pytest.raises(SystemExit):
        vp.main(cli(image_run["root"], genes, tmp_path / "x.jsonl", extra=["--questions", "colour"]))
    with pytest.raises(SystemExit):
        vp.main(cli(image_run["root"], genes, tmp_path / "x.jsonl", extra=["--min-frames", "1"]))
    only_short = tmp_path / "short.txt"
    only_short.write_text("gene_short_2718 probe /x\n")
    assert vp.main(cli(image_run["root"], only_short, tmp_path / "x.jsonl")) == 2
    assert not (tmp_path / "x.jsonl").exists()


def test_subset_of_questions_and_conditions(tmp_path, image_run):
    genes = image_run["out"].parent.parent / "genes.txt"
    out = tmp_path / "sub.jsonl"
    argv = cli(image_run["root"], genes, out)
    argv[argv.index("--conditions") + 1] = "real,blank"
    argv[argv.index("--questions") + 1] = "lean,speed"
    assert vp.main(argv) == 0
    records = read_jsonl(out)
    assert {r["condition"] for r in records} == {"real", "blank"}
    assert {r["question"] for r in records} == {"lean", "speed"} and len(records) == 3 * 2 * 2


def test_mock_path_imports_no_heavy_dependencies(tmp_path, image_run):
    genes = image_run["out"].parent.parent / "genes.txt"
    for fmt, model in (("images", IMAGE_MODEL), ("video", VIDEO_MODEL)):
        argv = cli(image_run["root"], genes, tmp_path / f"{fmt}.jsonl", model=model, fmt=fmt)
        code = ("import sys; sys.path.insert(0, %r); import vlm_probe as m; rc = m.main(%r); "
                "bad = [k for k in ('torch', 'transformers', 'PIL', 'jinja2', 'gymnasium', 'jax', 'imageio') "
                "if k in sys.modules]; print('HEAVY', bad); sys.exit(3 if bad else rc)"
                % (os.path.join(REPO, "src"), argv))
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "HEAVY []" in proc.stdout


def test_failed_requests_are_recorded_and_stop_after_max_errors(tmp_path, image_run, monkeypatch):
    genes = image_run["out"].parent.parent / "genes.txt"

    def boom(self, req, temperature, top_p):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(vp.MockBackend, "answer", boom)
    out = tmp_path / "err.jsonl"
    assert vp.main(cli(image_run["root"], genes, out, extra=["--max-errors", "4"])) == 1
    assert not out.exists()
    partial = read_jsonl(str(out) + ".partial")
    assert len(partial) == 4 and all("out of memory" in r["error"] and r["correct"] is None for r in partial)
    meta = json.loads((tmp_path / "err.meta.json").read_text())
    assert not meta["complete"] and meta["counts"]["errors"] == 4


# --------------------------------------------------------------------------- #
# HF glue with fake heavy modules
# --------------------------------------------------------------------------- #
class _FakeProcessor:
    boi_token = "<start_of_image>"

    def __init__(self, drop=0):
        self.drop = drop

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True
        parts = [("<start_of_image>" if i["type"] == "image" else i["text"]) for m in messages
                 for i in m["content"]]
        return "".join(parts).replace("<start_of_image>", "", self.drop)


class _FakeHFObserver:
    instances = []

    def __init__(self, model_id, revision, dtype="bfloat16", max_new_tokens=512):
        self.args = (model_id, revision, dtype, max_new_tokens)
        self.processor = _FakeProcessor()
        self.calls = []
        _FakeHFObserver.instances.append(self)

    def _generate(self, messages):
        self.calls.append({"messages": copy.deepcopy(messages),
                           "temperature": os.environ.get("VLM_OBSERVER_TEMPERATURE"),
                           "seed": os.environ.get("VLM_OBSERVER_SEED")})
        return "**B**"


def _fake_image_modules(monkeypatch):
    _FakeHFObserver.instances = []
    monkeypatch.setitem(sys.modules, "behavior_observer",
                        types.SimpleNamespace(HFObserver=_FakeHFObserver))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="4.99.0"))
    monkeypatch.delenv("VLM_OBSERVER_TEMPERATURE", raising=False)


def test_hf_image_backend_glue(tmp_path, image_run, monkeypatch):
    _fake_image_modules(monkeypatch)
    genes = image_run["out"].parent.parent / "genes.txt"
    out = tmp_path / "hf.jsonl"
    argv = cli(image_run["root"], genes, out, extra=["--questions", "lean"])
    argv[argv.index("--backend") + 1] = "hf"
    assert vp.main(argv) == 0
    assert len(_FakeHFObserver.instances) == 1                    # loaded once
    obs = _FakeHFObserver.instances[0]
    assert obs.args == (IMAGE_MODEL, "main", "bfloat16", 24)
    assert len(obs.calls) == 9 and all(c["temperature"] == "0.0" for c in obs.calls)
    for call in obs.calls:
        user = call["messages"][1]["content"]
        assert [i["type"] for i in user] == ["text"] + ["image"] * 16 + ["text"]
        assert user[0]["text"].endswith("Frames 1-16 in time order:\n")
        assert "Question:" in user[-1]["text"]
    assert "VLM_OBSERVER_TEMPERATURE" not in os.environ
    records = read_jsonl(out)
    assert all(r["parsed_letter"] == "B" and r["request"]["image_start_tokens"] == 16 for r in records)
    # A template that loses an image fails the request instead of answering.
    obs.processor = _FakeProcessor(drop=1)
    clip = vp.load_clips(image_run["root"], [("gene_run_8642", "probe")], "Walker2d-v5", 16)[0][0]
    req, _, _ = vp.build_request(clip, vp.QUESTIONS["lean"], [f["path"] for f in clip.frames], "images", 0)
    backend = vp.HFImageBackend.__new__(vp.HFImageBackend)
    backend.observer, backend.boi_token = obs, "<start_of_image>"
    with pytest.raises(vp.ProbeError, match="15 <start_of_image> for 16 frames"):
        backend.answer(req, 0.0, 1.0)


def test_hf_image_backend_needs_a_countable_image_token(tmp_path, image_run, monkeypatch):
    _fake_image_modules(monkeypatch)
    monkeypatch.setattr(_FakeProcessor, "boi_token", None)
    genes = image_run["out"].parent.parent / "genes.txt"
    argv = cli(image_run["root"], genes, tmp_path / "x.jsonl", extra=["--questions", "lean"])
    argv[argv.index("--backend") + 1] = "hf"
    assert vp.main(argv) == 2                                      # cannot check the image count
    assert not (tmp_path / "x.jsonl").exists() and not (tmp_path / "x.jsonl.partial").exists()
    # A processor with only image_token (LLaVA / Qwen-VL style) is counted by that token.
    monkeypatch.setattr(_FakeProcessor, "image_token", "<start_of_image>", raising=False)
    assert vp.main(argv) == 0
    assert all(r["request"]["image_start_tokens"] == 16 for r in read_jsonl(tmp_path / "x.jsonl"))


class _FakeVideoObserver:
    instances = []
    info_override = None

    def __init__(self, model_id, revision, dtype="bfloat16", max_new_tokens=2048):
        self.info = {"observer": "fake video"}
        self.calls = []
        self.last_request_info = None
        _FakeVideoObserver.instances.append(self)

    def observe(self, system_prompt, segments, clips, frame_size):
        self.calls.append({"segments": list(segments), "clips": copy.deepcopy(clips),
                           "frame_size": frame_size, "seed": os.environ.get("VLM_OBSERVER_SEED")})
        n = len(clips[0]["paths"])
        self.last_request_info = _FakeVideoObserver.info_override or {
            "frames_per_video": [n], "video_tokens_per_video": [144 * n], "video_tokens_per_frame": 144,
            "pixel_values_videos_shape": [1, n, 3, 336, 336]}
        return "A"


def test_hf_video_backend_glue(tmp_path, image_run, monkeypatch):
    _FakeVideoObserver.instances = []
    monkeypatch.setattr(al, "HFVideoObserver", _FakeVideoObserver)
    genes = image_run["out"].parent.parent / "genes.txt"
    out = tmp_path / "video.jsonl"
    argv = cli(image_run["root"], genes, out, model=VIDEO_MODEL, fmt="video",
               extra=["--questions", "speed", "--video-tokens-per-frame", "144"])
    argv[argv.index("--backend") + 1] = "hf"
    assert vp.main(argv) == 0
    obs = _FakeVideoObserver.instances[0]
    assert len(obs.calls) == 9
    for call in obs.calls:
        assert len(call["clips"]) == 1 and len(call["clips"][0]["paths"]) == 16
        assert call["segments"][0].endswith(call["clips"][0]["label"] + "\n")
        assert call["frame_size"] == (FRAME_W, FRAME_H)
    _FakeVideoObserver.info_override = {"frames_per_video": [16], "video_tokens_per_video": [16 * 196],
                                        "video_tokens_per_frame": 196,
                                        "pixel_values_videos_shape": [1, 16, 3, 336, 336]}
    argv[argv.index("--out") + 1] = str(tmp_path / "video2.jsonl")
    try:
        assert vp.main(argv) == 1
    finally:
        _FakeVideoObserver.info_override = None
    records = read_jsonl(tmp_path / "video2.jsonl")
    assert all("196 video tokens per frame, expected 144" in r["error"] for r in records)


def test_check_video_request_info():
    good = {"frames_per_video": [16], "video_tokens_per_video": [2304], "video_tokens_per_frame": 144,
            "pixel_values_videos_shape": [1, 16, 3, 336, 336]}
    vp.check_video_request_info(good, 16, 144)
    vp.check_video_request_info(good, 16, None)
    for change, msg in (({"frames_per_video": [16, 16]}, "one video"),
                        ({"video_tokens_per_video": [2304, 2304]}, "one video token run"),
                        ({"pixel_values_videos_shape": [1, 8, 3, 336, 336]}, "pixel_values_videos"),
                        ({"video_tokens_per_frame": 196}, "expected 144")):
        with pytest.raises(vp.ProbeError, match=msg):
            vp.check_video_request_info(dict(good, **change), 16, 144)
    with pytest.raises(vp.ProbeError, match="no request info"):
        vp.check_video_request_info(None, 16, None)


# --------------------------------------------------------------------------- #
# analyze_probe
# --------------------------------------------------------------------------- #
OPTIONS = {"alternation": ["alternate", "together"], "speed": ["slow", "moderate", "fast"],
           "flight": ["yes", "no"], "lean": ["forward", "upright", "backward"], "fall": ["yes", "no"]}


def _rec(model, clip, cond, q, truth, answer, error=None):
    keys = OPTIONS[q]
    return {"schema": "vlm-probe-v1", "model_id": model, "input_format": "images", "backend": "mock",
            "temperature": 0.0, "clip_id": clip, "condition": cond, "question": q,
            "options": [k.title() for k in keys], "option_keys": keys, "correct_key": truth,
            "correct_letter": "ABC"[keys.index(truth)],
            "parsed_key": answer, "parsed_letter": "ABC"[keys.index(answer)] if answer else None,
            "correct": None if error else answer == truth, "error": error}


def synthetic_records():
    """'perceiver': motion (alternation, speed) right on 36/40 real clips, 20/40 shuffled or blank;
    static (flight, lean) right 36/40 on real and shuffled, 20/40 blank. 'blind': always the first
    option (50% on balanced binary truth)."""
    recs = []
    for i in range(40):
        clip = f"c{i}"
        for q in ("alternation", "speed", "flight", "lean"):
            keys = OPTIONS[q]
            truth = keys[i % 2]
            wrong = keys[(i + 1) % 2]
            for cond in ("real", "shuffled", "blank"):
                if q in ("flight", "lean"):
                    good = i >= 4 if cond != "blank" else i % 2 == 0
                else:
                    good = i >= 4 if cond == "real" else i % 2 == 0
                recs.append(_rec("perceiver", clip, cond, q, truth, truth if good else wrong))
                recs.append(_rec("blind", clip, cond, q, truth, keys[0]))
    recs.append(_rec("blind", "c0", "real", "fall", "yes", None))                         # unparsed
    recs.append(_rec("blind", "c1", "real", "fall", "no", None, error="RuntimeError: x"))
    return recs


def test_exact_tests():
    assert ap.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert ap.mcnemar_exact(3, 3) == 1.0 and ap.mcnemar_exact(0, 0) == 1.0
    assert ap.mcnemar_exact(1, 5) == pytest.approx(14 / 64)
    assert ap.binom_sf(10, 10, 0.5) == pytest.approx(0.5 ** 10)
    assert ap.binom_sf(0, 10, 0.3) == pytest.approx(1.0)
    assert ap.binom_two_sided(5, 10, 0.5) == pytest.approx(1.0)
    assert ap.binom_two_sided(9, 10, 0.5) == pytest.approx(22 / 1024)
    assert ap.poisson_binomial_sf(7, [0.6] * 12) == pytest.approx(ap.binom_sf(7, 12, 0.6))
    assert ap.poisson_binomial_sf(1, [0.5, 0.0]) == pytest.approx(0.5)


def test_analyze_detects_a_planted_motion_effect(tmp_path):
    path = tmp_path / "syn.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in synthetic_records()))
    out = tmp_path / "report"
    assert ap.main([str(path), "--out-dir", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["exploratory"] is True
    per = rep["models"]["perceiver [images]"]
    real = per["per_question"]["alternation"]["real"]
    assert real["n"] == 40 and real["accuracy"] == pytest.approx(0.9)
    assert real["majority_accuracy"] == pytest.approx(0.5) and real["chance"] == pytest.approx(0.5)
    assert real["p_greater_than_majority"] == pytest.approx(ap.binom_sf(36, 40, 0.5)) and \
        real["p_greater_than_majority"] < 1e-5
    pair = per["paired"]["alternation"]["shuffled"]
    assert pair["n_pairs"] == 40 and pair["b_real_only"] == 18 and pair["c_other_only"] == 2
    assert pair["p_mcnemar"] == pytest.approx(ap.mcnemar_exact(18, 2)) and pair["p_mcnemar"] < 0.001
    motion = per["kinds"]["motion"]
    assert motion["questions"] == ["alternation", "speed"]
    assert motion["conditions"]["real"]["n"] == 80 and motion["conditions"]["real"]["accuracy"] == pytest.approx(0.9)
    assert motion["conditions"]["real"]["majority_baseline"] == pytest.approx(0.5)
    assert motion["paired"]["shuffled"]["b_real_only"] == 36 and motion["paired"]["shuffled"]["c_other_only"] == 4
    assert motion["paired"]["shuffled"]["p_mcnemar"] == pytest.approx(ap.mcnemar_exact(36, 4))
    assert motion["paired"]["shuffled"]["p_mcnemar"] < 1e-6
    assert motion["conditions"]["shuffled"]["p_greater_than_baseline"] > 0.3
    static = per["kinds"]["static"]
    assert static["questions"] == ["flight", "lean"] and static["conditions"]["real"]["n"] == 80
    assert static["paired"]["shuffled"]["p_mcnemar"] == 1.0          # shuffling does not hurt single-frame cues
    assert static["paired"]["blank"]["p_mcnemar"] < 0.001
    speed = per["per_question"]["speed"]["real"]
    assert speed["chance"] == pytest.approx(1 / 3) and speed["majority_accuracy"] == pytest.approx(0.5)
    assert per["motion_pattern_unadjusted"] is True and "event" not in per["kinds"]
    blind = rep["models"]["blind [images]"]
    assert blind["motion_pattern_unadjusted"] is False
    assert blind["kinds"]["motion"]["paired"]["shuffled"]["p_mcnemar"] == 1.0
    assert blind["per_question"]["alternation"]["real"]["answer_distribution"] == {"alternate": 40}
    assert blind["errors"] == 1 and blind["unparsed"] == 1
    fall = blind["per_question"]["fall"]["real"]
    assert fall["n"] == 1 and fall["errors"] == 1 and fall["unparsed"] == 1 and fall["accuracy"] == 0
    assert fall["p_greater_than_majority"] == 1.0
    md = (out / "report.md").read_text()
    assert "exploratory" in md.lower() and "No decision or gate" in md and "McNemar" in md
    assert "## perceiver [images]" in md and "**seen**" in md and "**not seen**" in md


def test_analyze_refuses_duplicates_and_reads_several_files(tmp_path, image_run):
    recs = synthetic_records()
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in recs[:10]))
    b.write_text("".join(json.dumps(r) + "\n" for r in recs[5:20]))
    assert ap.main([str(a), str(b), "--out-dir", str(tmp_path / "r")]) == 2
    b.write_text("".join(json.dumps(r) + "\n" for r in recs[10:20]))
    assert ap.main([str(a), str(b), "--out-dir", str(tmp_path / "r")]) == 0
    # The mock run's own output goes through the analysis too.
    assert ap.main([str(image_run["out"]), "--out-dir", str(tmp_path / "mock")]) == 0
    rep = json.loads((tmp_path / "mock" / "report.json").read_text())
    model = rep["models"][f"{IMAGE_MODEL} [images]"]
    assert set(model["kinds"]) == {"motion", "event", "static"}
    assert model["per_question"]["fall"]["real"]["truth_distribution"] == {"no": 2, "yes": 1}


# --------------------------------------------------------------------------- #
# select_probe_genes
# --------------------------------------------------------------------------- #
def _make_gene(root, gene_id, ret, env="Walker2d-v5", actor=True, max_steps=500_000):
    d = root / gene_id
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"env": {"name": env}, "max_steps": max_steps}))
    (d / "descriptors.json").write_text(json.dumps({"mean_return_per_seed": [ret, ret + 1.0]}))
    if actor:
        (d / "actor.pkl").write_bytes(b"x")


def test_select_probe_genes(tmp_path):
    runs = tmp_path / "runs"
    for i in range(30):
        _make_gene(runs, f"g{i:02d}", 100.0 * (29 - i) + 33.0)       # g29 lowest, g00 highest
    _make_gene(runs, "cheetah", 5000.0, env="HalfCheetah-v4")
    _make_gene(runs, "noactor", 5000.0, actor=False)
    _make_gene(runs, "otherbudget", 50.0, max_steps=100_000)
    out = tmp_path / "probe"
    assert spg.main(["--runs-root", str(runs), "--n", "6", "--out-dir", str(out)]) == 0
    lines = [line.split() for line in (out / "genes.txt").read_text().splitlines()]
    assert all(len(line) == 3 and line[1] == "probe" for line in lines)
    assert lines[0][2] == str((runs / lines[0][0]).resolve())
    rec = json.loads((out / "genes.json").read_text())
    assert rec["pool"] == 31 and rec["skipped"] == {"env is not Walker2d-v5": 1, "no actor.pkl": 1}
    returns = [g["return"] for g in rec["selected"]]
    assert returns == sorted(returns) and len({g["gene_id"] for g in rec["selected"]}) == 6
    # 31 genes in 6 bins; ranked: g29 (33), otherbudget (50), g28, g27, ..., g00.
    assert [g["bin_ranks"] for g in rec["selected"]] == [[0, 4], [5, 9], [10, 14], [15, 19], [20, 24], [25, 30]]
    assert [g["gene_id"] for g in rec["selected"]] == ["g28", "g23", "g18", "g13", "g08", "g03"]
    first = (out / "genes.txt").read_text()
    assert spg.main(["--runs-root", str(runs), "--n", "6", "--out-dir", str(out)]) == 0
    assert (out / "genes.txt").read_text() == first                  # deterministic
    assert spg.main(["--runs-root", str(runs), "--n", "6", "--out-dir", str(out), "--max-steps", "auto",
                     "--min-return", "500"]) == 0
    rec = json.loads((out / "genes.json").read_text())
    assert rec["pool"] == 25 and min(g["return"] for g in rec["selected"]) >= 500
    with pytest.raises(SystemExit, match="cannot pick 40"):
        spg.main(["--runs-root", str(runs), "--n", "40", "--out-dir", str(out)])


# --------------------------------------------------------------------------- #
# Shell scripts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["probe_vlm.sbatch", "capture.sbatch"])
def test_shell_syntax(name):
    subprocess.run(["bash", "-n", os.path.join(SCRIPTS, name)], check=True)


FAKE_CAPTURE = """import argparse, os, sys
p = argparse.ArgumentParser()
p.add_argument("--out-dir")
a, _ = p.parse_known_args()
gene = os.path.basename(a.out_dir)
if gene in os.environ.get("FAKE_CAPTURE_FAIL", "").split(","):
    sys.exit(5)
os.makedirs(a.out_dir, exist_ok=True)
for name in ("manifest.json", "states.npz"):
    open(os.path.join(a.out_dir, name), "w").write("{}")
open(os.path.join(a.out_dir, "argv.txt"), "w").write(" ".join(sys.argv[1:]))
"""


def _capture_env(tmp_path, parents, **extra):
    repo = tmp_path / "repo"
    (repo / "sota" / "XQC" / "pace").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "multiaux").mkdir(parents=True, exist_ok=True)
    (repo / "sota" / "XQC" / "train_xqc.py").write_text("")
    shutil.copy(os.path.join(SCRIPTS, "common.sh"), repo / "scripts" / "multiaux" / "common.sh")
    (repo / "sota" / "XQC" / "pace" / "env.sh").write_text(f'python() {{ "{sys.executable}" "$@"; }}\n')
    (repo / "sota" / "XQC" / "capture_xqc_rollout.py").write_text(FAKE_CAPTURE)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 1\n")
    (bin_dir / "nvidia-smi").chmod(0o755)
    pfile = tmp_path / "parents.txt"
    pfile.write_text(parents)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CAPTURE_ROOT", "MIN_TOP", "MIN_BOTTOM", "PARENTS_FILE", "SLURM_JOB_ID",
                        "EPISODES", "RENDER_EPISODES")}
    env.update(PATH=f"{bin_dir}:{os.environ['PATH']}", MULTIAUX_ROOT=str(tmp_path / "ma"),
               MULTIAUX_REPO=str(repo), PARENTS_FILE=str(pfile), **extra)
    return env


def _run_capture(env):
    return subprocess.run(["bash", os.path.join(SCRIPTS, "capture.sbatch")], env=env,
                          capture_output=True, text=True)


def test_capture_sbatch_probe_roles_and_capture_root(tmp_path):
    probe_root = tmp_path / "ma" / "probe" / "captures"
    env = _capture_env(tmp_path, "g_a probe /runs/g_a\ng_b probe /runs/g_b\n",
                       CAPTURE_ROOT=str(probe_root), MIN_TOP="0", MIN_BOTTOM="0")
    r = _run_capture(env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (probe_root / "g_a" / "manifest.json").exists() and (probe_root / "g_b" / "states.npz").exists()
    assert not (tmp_path / "ma" / "stage1").exists()
    assert "all ok: 2" in r.stdout
    # The default minimums still refuse other roles.
    r = _run_capture({k: v for k, v in env.items() if k not in ("MIN_TOP", "MIN_BOTTOM")})
    assert r.returncode != 0 and "bad role 'probe'" in r.stderr and "MIN_TOP=0 MIN_BOTTOM=0" in r.stderr
    # With minimums 0 the job still fails when nothing was captured.
    env2 = _capture_env(tmp_path, "g_c probe /runs/g_c\n", CAPTURE_ROOT=str(probe_root),
                        MIN_TOP="0", MIN_BOTTOM="0", FAKE_CAPTURE_FAIL="g_c")
    r = _run_capture(env2)
    assert r.returncode != 0 and "no capture succeeded" in r.stderr


def test_capture_sbatch_default_root_unchanged(tmp_path):
    env = _capture_env(tmp_path, "g_a top /r\ng_b top /r\ng_c bottom /r\ng_d bottom /r\n")
    r = _run_capture(env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(os.listdir(tmp_path / "ma" / "stage1" / "captures")) == [
        ".partial", "capture_status.tsv", "g_a", "g_b", "g_c", "g_d"]
    env = _capture_env(tmp_path, "g_e top /r\ng_f bottom /r\n", FAKE_CAPTURE_FAIL="g_e,g_f")
    r = _run_capture(env)
    assert r.returncode != 0 and "not enough captures" in r.stderr


def test_capture_sbatch_episodes(tmp_path):
    parents = "g_a top /r\ng_b top /r\ng_c bottom /r\ng_d bottom /r\n"
    captures = tmp_path / "ma" / "stage1" / "captures"
    # Default: one episode, as before EPISODES existed.
    r = _run_capture(_capture_env(tmp_path, parents))
    assert r.returncode == 0, r.stdout + r.stderr
    argv = (captures / "g_a" / "argv.txt").read_text()
    assert "--episodes 1 --render-episodes 1 --max-steps 1000" in argv
    assert "--clip-start 400 --clip-frames 16 --clip-stride 8 --recolor-legs" in argv
    # EPISODES=3 (the axis discovery screen): three episodes, frames for the first only.
    other = tmp_path / "ma" / "axes" / "captures"
    r = _run_capture(_capture_env(tmp_path, parents, EPISODES="3", CAPTURE_ROOT=str(other)))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--episodes 3 --render-episodes 1 " in (other / "g_a" / "argv.txt").read_text()
    assert "3 episode(s) per gene" in r.stdout
    for bad in ({"EPISODES": "0"}, {"EPISODES": "two"}, {"RENDER_EPISODES": "0"}):
        r = _run_capture(_capture_env(tmp_path, parents, CAPTURE_ROOT=str(tmp_path / "bad"), **bad))
        assert r.returncode != 0 and "must be" in r.stderr
        assert not (tmp_path / "bad" / "g_a").exists()


def _probe_env(tmp_path, **extra):
    root = tmp_path / "multiaux"
    (root / "probe" / "captures").mkdir(parents=True)
    (root / "probe" / "genes.txt").write_text("g_a probe /x\n")
    hf = tmp_path / "hf"
    snap = hf / "hub" / f"models--{VIDEO_MODEL.replace('/', '--')}" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FAKE_UV_ARGS"\nexit 3\n')
    (bin_dir / "uv").chmod(0o755)
    (bin_dir / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 1\n")
    (bin_dir / "nvidia-smi").chmod(0o755)
    drop = ("MODEL_ID", "INPUT_FORMAT", "OUT", "CAPTURE_ROOT", "GENES_FILE", "HF_HOME", "HF_HUB_OFFLINE",
            "SLURM_JOB_ID", "OVERWRITE", "VIDEO_TOKENS_PER_FRAME", "MIN_GPU_MEM_GB", "CONDITIONS",
            "QUESTIONS", "SEED", "TEMPERATURE", "TOP_P", "MAX_NEW_TOKENS", "MIN_FRAMES")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(PATH=f"{bin_dir}:{os.environ['PATH']}", MULTIAUX_ROOT=str(root), MULTIAUX_REPO=REPO,
               MULTIAUX_HF_HOME=str(hf), MULTIAUX_UV_CACHE_DIR=str(tmp_path / "uvcache"),
               FAKE_UV_ARGS=str(tmp_path / "uv_args.txt"), **extra)
    return root, env


def _run_probe_sbatch(env):
    return subprocess.run(["bash", os.path.join(SCRIPTS, "probe_vlm.sbatch")], env=env,
                          capture_output=True, text=True)


def _uv_args(tmp_path):
    return (tmp_path / "uv_args.txt").read_text().splitlines()


def test_probe_vlm_sbatch_defaults(tmp_path):
    root, env = _probe_env(tmp_path, MODEL_ID=VIDEO_MODEL)
    r = _run_probe_sbatch(env)
    out = root / "probe" / "llava-hf--LLaVA-NeXT-Video-7B-32K-hf.jsonl"
    assert r.returncode != 0 and f"wrote no {out}" in r.stderr, r.stderr
    args = _uv_args(tmp_path)
    assert args[:6] == ["run", "--isolated", "--project", "src/observer_env", "python", "src/vlm_probe.py"]
    expect = {"--capture-root": str(root / "probe" / "captures"), "--genes-file": str(root / "probe" / "genes.txt"),
              "--model-id": VIDEO_MODEL, "--input-format": "auto", "--conditions": "real,shuffled,blank",
              "--questions": "all", "--seed": "0", "--temperature": "0", "--backend": "hf", "--out": str(out),
              "--min-frames": "16", "--max-new-tokens": "24"}
    for flag, value in expect.items():
        assert args[args.index(flag) + 1] == value, flag
    assert "--video-tokens-per-frame" not in args and "--overwrite" not in args
    settings = (root / "probe" / "llava-hf--LLaVA-NeXT-Video-7B-32K-hf.env").read_text()
    assert f"MODEL_ID={VIDEO_MODEL}" in settings and "INPUT_FORMAT=auto" in settings


def test_probe_vlm_sbatch_options_and_refusals(tmp_path):
    root, env = _probe_env(tmp_path)
    r = _run_probe_sbatch(env)
    assert r.returncode != 0 and "MODEL_ID must be set" in r.stderr
    r = _run_probe_sbatch(dict(env, MODEL_ID=VIDEO_MODEL, INPUT_FORMAT="gif"))
    assert r.returncode != 0 and "INPUT_FORMAT must be auto, images or video" in r.stderr
    r = _run_probe_sbatch(dict(env, MODEL_ID=IMAGE_MODEL))
    assert r.returncode != 0 and "has no snapshot of google/gemma-3-27b-it" in r.stderr
    assert not (tmp_path / "uv_args.txt").exists()
    out = root / "probe" / "mine.jsonl"
    out.write_text("")
    r = _run_probe_sbatch(dict(env, MODEL_ID=VIDEO_MODEL, OUT=str(out)))
    assert r.returncode != 0 and "exists; set OUT" in r.stderr
    r = _run_probe_sbatch(dict(env, MODEL_ID=VIDEO_MODEL, OUT=str(out), OVERWRITE="1",
                               INPUT_FORMAT="video", VIDEO_TOKENS_PER_FRAME="144", QUESTIONS="speed,lean"))
    args = _uv_args(tmp_path)
    assert "--overwrite" in args and args[args.index("--video-tokens-per-frame") + 1] == "144"
    assert args[args.index("--input-format") + 1] == "video" and args[args.index("--questions") + 1] == "speed,lean"
    r = _run_probe_sbatch(dict(env, MODEL_ID=VIDEO_MODEL, GENES_FILE=str(tmp_path / "nope.txt")))
    assert r.returncode != 0 and "GENES_FILE" in r.stderr
    r = _run_probe_sbatch(dict(env, MODEL_ID=VIDEO_MODEL, OUT=str(root / "x.json")))
    assert r.returncode != 0 and "must end in .jsonl" in r.stderr
    text = open(os.path.join(SCRIPTS, "probe_vlm.sbatch")).read()
    assert '#SBATCH -C "gpu-a100|gpu-a40|gpu-l40s|gpu-h100|gpu-h200"' in text
    assert '-C "gpu-h100|gpu-h200|A100-80GB"' in text
