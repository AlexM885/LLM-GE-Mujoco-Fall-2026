"""Tests for the VLM library emitter (src/aux_library.py), mock backend only.

Run from the repo root in the XQC venv (no torch, no GPU):
    python -m pytest sota/XQC/tests/test_aux_library.py -q
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import types
import zlib

import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(XQC_DIR))
sys.path.insert(0, XQC_DIR)

from xqc.envs import multi_aux as ma  # noqa: E402

_spec = importlib.util.spec_from_file_location("aux_library", os.path.join(REPO, "src", "aux_library.py"))
al = importlib.util.module_from_spec(_spec)
sys.modules["aux_library"] = al
_spec.loader.exec_module(al)

WALKER = al.ENV_SPECS["Walker2d-v5"]
MODES = ("visual", "blank", "shuffled", "text")
FRAME_W, FRAME_H = 8, 6

#: gene_id -> (role, fitness, [(episode, step), ...] frames). Gene ids are
#: deliberately distinctive so a leak into the prompt is easy to spot.
PARENTS = {
    "gtop_aaa111": ("top", 6931.0, [(0, 400 + 6 * i) for i in range(8)]),
    "gtop_bbb222": ("top", 5000.0, [(0, 400 + 6 * i) for i in range(4)]),
    "gbot_ccc333": ("bottom", 800.0, [(0, 50), (0, 56), (0, 62)]),
    "gbot_ddd444": ("bottom", 120.0, [(0, 100 + 6 * i) for i in range(4)]
                    + [(1, 200 + 6 * i) for i in range(4)]),
}
TOP = "gtop_aaa111,gtop_bbb222"
BOTTOM = "gbot_ccc333,gbot_ddd444"


# --------------------------------------------------------------------------- #
# Fake capture root
# --------------------------------------------------------------------------- #
def _states(rng, top: bool, n: int = 300) -> dict:
    obs = np.zeros((n, 17), dtype=np.float32)
    obs[:, 0] = rng.normal(1.2 if top else 1.0, 0.05 if top else 0.1, n)
    obs[:, 1] = rng.normal(0.0, 0.1, n)
    obs[:, 2:8] = rng.normal(0.0, 0.4, (n, 6))
    obs[:, 8] = rng.uniform(1.0, 3.0, n) if top else rng.uniform(0.2, 1.5, n)
    obs[:, 9] = rng.normal(0.0, 0.5, n)
    obs[:, 10] = rng.normal(0.0, 1.0, n)
    obs[:, 11:17] = rng.normal(0.0, 3.0, (n, 6))
    vx = obs[:, 8].astype(float)
    return {
        "obs": obs, "action": rng.uniform(-1, 1, (n, 6)).astype(np.float32),
        "episode": np.zeros(n, np.int32), "step": np.arange(1, n + 1, dtype=np.int32),
        "x_position": np.cumsum(vx) * 0.008, "x_velocity": vx,
        "reward": vx + 1.0, "reward_forward": vx, "reward_ctrl": np.full(n, -0.01),
        "reward_survive": np.ones(n), "torso_z": obs[:, 0].astype(float),
        "pitch": obs[:, 1].astype(float), "terminated": np.zeros(n, np.uint8),
        "foot_contact": rng.integers(0, 2, (n, 2)).astype(np.uint8),
        "foot_geom_names": np.asarray(["foot_geom", "foot_left_geom"], dtype=str),
    }


def make_capture_root(root, env_id="Walker2d-v5", with_states=True):
    rng = np.random.default_rng(0)
    for g, (gene_id, (role, fitness, frames)) in enumerate(PARENTS.items()):
        d = os.path.join(root, gene_id)
        os.makedirs(os.path.join(d, "frames"))
        entries = []
        for i, (ep, step) in enumerate(frames):
            name = f"frames/frame_{i:04d}_ep{ep}_step{step:04d}.png"
            with open(os.path.join(d, name), "wb") as fh:
                fh.write(al.png_bytes(FRAME_W, FRAME_H, (40 + 50 * g, 10 + 9 * i, 200)))
            entries.append({"index": i, "episode": ep, "step": step, "file": name})
        episodes = []
        for ep in sorted({e for e, _ in frames}):
            episodes.append({
                "index": ep, "seed": 1000 + ep, "return": fitness, "steps": 1000 if role == "top" else 300,
                "terminated": role != "top", "termination_step": None if role == "top" else 300,
                "distance": 30.0 if role == "top" else 2.0, "mean_torso_z": 1.2 if role == "top" else 1.0,
                "final_torso_z": 1.2, "mean_pitch": 0.01, "final_pitch": 0.3,
                "mean_control_cost": 0.002, "return_forward": fitness * 0.7,
                "foot_contact_0": 0.4, "foot_contact_1": 0.35,
                "foot_geom_names": ["foot_geom", "foot_left_geom"],
                "frame_steps": [s for e, s in frames if e == ep], "clip_source": "window", "dt": 0.008,
            })
        telemetry = {
            "env": env_id, "source": "capture_xqc_rollout.py", "seed_index": 0,
            "run_dir": f"/storage/runs/llmge/{gene_id}", "episodes": episodes, "frames": entries,
            "frame_mode": "clip", "clip": {"start": 400, "frames": 24, "stride": 6},
            "leg_colors": {"red": "left leg", "blue": "right leg"},
        }
        with open(os.path.join(d, "telemetry.json"), "w") as fh:
            json.dump(telemetry, fh)
        if with_states:
            np.savez(os.path.join(d, "states.npz"), **_states(rng, role == "top"))
    return root


def png_pixels(path):
    """(width, height, raw scanline bytes) without PIL/imageio."""
    with open(path, "rb") as fh:
        data = fh.read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        if tag == b"IHDR":
            size = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    return size[0], size[1], zlib.decompress(idat)


def cli_args(root, out, fitness_map=None, modes="visual,blank,shuffled,text", samples=2, extra=()):
    args = ["--capture-root", str(root), "--top-gene-ids", TOP, "--bottom-gene-ids", BOTTOM,
            "--env-id", "Walker2d-v5", "--modes", modes, "--samples", str(samples),
            "--temperature", "0.7", "--top-p", "0.95", "--seed-base", "0",
            "--model-id", "google/gemma-3-27b-it", "--backend", "mock", "--out-dir", str(out),
            "--max-frames-per-parent", "4", "--n-components", "5", "--max-new-tokens", "2048"]
    if fitness_map:
        args += ["--fitness-map", str(fitness_map)]
    return args + list(extra)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One full mock run (4 modes x 2 samples), recording every backend call."""
    base = tmp_path_factory.mktemp("emit")
    root = make_capture_root(str(base / "captures"))
    fmap = base / "fitness.json"
    fmap.write_text(json.dumps({g: v[1] for g, v in PARENTS.items()}))
    out = base / "out"
    calls = []
    original = al.MockBackend.generate

    def recording(self, user_text, frames, **kw):
        calls.append({**kw, "frames": list(frames), "text": user_text,
                      "env_seed": os.environ.get("VLM_OBSERVER_SEED"),
                      "env_temp": os.environ.get("VLM_OBSERVER_TEMPERATURE"),
                      "env_top_p": os.environ.get("VLM_OBSERVER_TOP_P")})
        return original(self, user_text, frames, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("VLM_OBSERVER_SEED", raising=False)
        mp.setattr(al.MockBackend, "generate", recording)
        rc = al.main(cli_args(root, out, fmap))
        leaked_env = os.environ.get("VLM_OBSERVER_SEED")
    libs = {}
    for mode in MODES:
        for k in range(2):
            with open(out / f"library_{mode}_s{k}.json") as fh:
                libs[(mode, k)] = json.load(fh)
    with open(out / "summary.json") as fh:
        summary = json.load(fh)
    return {"rc": rc, "out": out, "root": root, "libs": libs, "summary": summary,
            "calls": calls, "leaked_env": leaked_env}


def first_call(run, mode, seed):
    return next(c for c in run["calls"] if c["mode"] == mode and c["seed"] == seed and c["attempt"] == 1)


# --------------------------------------------------------------------------- #
# End-to-end mock run
# --------------------------------------------------------------------------- #
def test_outputs_and_metadata(run):
    assert run["rc"] == 0
    names = sorted(os.listdir(run["out"]))
    assert names == sorted([f"library_{m}_s{k}.json" for m in MODES for k in range(2)]
                           + ["summary.json", "blank_frames"])
    for (mode, k), lib in run["libs"].items():
        assert lib["schema"] == ma.LIBRARY_SCHEMA
        assert lib["name"] == f"vlm_{mode}_s{k}"
        assert lib["source"] == ("text" if mode == "text" else "vlm")
        assert lib["mode"] == mode and lib["sample"] == k and lib["seed"] == k
        assert lib["temperature"] == 0.7 and lib["top_p"] == 0.95
        assert lib["model_id"] == "google/gemma-3-27b-it" and lib["env"] == "Walker2d-v5"
        assert re.fullmatch(r"[0-9a-f]{64}", lib["prompt_hash"])
        assert lib["parents"]["P1"] == {"gene_id": "gtop_aaa111", "role": "top", "fitness": 6931.0,
                                        "capture_return": 6931.0, "n_frames": 4}
        assert lib["parents"]["P4"]["role"] == "bottom"
        assert lib["validation_states"] == {"source": "recorded states.npz from 4/4 parents",
                                            "synthetic": False, "n_states": 1200}
        assert lib["usable"] is True and lib["error"] is None
        assert 1 <= lib["attempts"] <= 2 and len(lib["raw_responses"]) == lib["attempts"]
        assert all(len(r) <= al.RAW_RESPONSE_CHARS for r in lib["raw_responses"])
        for comp in lib["components"]:
            assert set(comp) >= {"name", "description", "evidence", "code", "stats", "flags"}
            assert set(comp["stats"]) >= {"mean", "std", "min", "max", "frac_outside_unit",
                                          "fail_rate", "n_states", "synthetic"}
            assert comp["stats"]["n_states"] == 1200 and comp["stats"]["synthetic"] is False
            assert set(comp["stats"]["parent_means"]) == {"P1", "P2", "P3", "P4"}
        for rej in lib["rejected"]:
            assert set(rej) >= {"name", "code", "reason"}
    # Sampling settings reach the observer through its env vars, then are restored.
    for c in run["calls"]:
        assert c["env_seed"] == str(c["seed"]) and c["env_temp"] == "0.7" and c["env_top_p"] == "0.95"
    assert run["leaked_env"] is None
    # Same seeds across modes.
    assert {(c["mode"], c["seed"]) for c in run["calls"] if c["attempt"] == 1} == \
        {(m, k) for m in MODES for k in range(2)}


def test_labels_and_identical_text(run):
    libs = run["libs"]
    visual = libs[("visual", 0)]["prompt"]
    expected = [
        "  Images 1-4: parent P1 (top group, eval return 6931), episode 0, env steps 406-442, every 12 steps",
        "  Images 5-8: parent P2 (top group, eval return 5000), episode 0, env steps 400-418, every 6 steps",
        "  Images 9-11: parent P3 (bottom group, eval return 800), episode 0, env steps 50-62, every 6 steps",
        "  Images 12-13: parent P4 (bottom group, eval return 120), episode 0, env steps 106-118, every 12 steps",
        "  Images 14-15: parent P4 (bottom group, eval return 120), episode 1, env steps 206-218, every 12 steps",
    ]
    assert "\n".join(expected) in visual
    assert "You are given 15 images" in visual
    assert "red = left leg" in visual and "blue = right leg" in visual
    # visual / blank / shuffled see byte-identical text; only the images differ.
    for mode in ("blank", "shuffled"):
        assert libs[(mode, 0)]["prompt"] == visual
        assert libs[(mode, 0)]["prompt_hash"] == libs[("visual", 0)]["prompt_hash"]
    text = libs[("text", 0)]["prompt"]
    assert "No images are available" in text and "Images 1-4" not in text
    assert libs[("text", 0)]["prompt_hash"] != libs[("visual", 0)]["prompt_hash"]

    def block(prompt, start, end):
        return prompt[prompt.index(start):prompt.index(end)]
    for start, end in (("Telemetry per parent and episode:", "YOUR TASK"),
                       ("Values seen in the states", "THE EVIDENCE")):
        assert len({block(lib["prompt"], start, end) for lib in libs.values()}) == 1
    telemetry = block(visual, "Telemetry per parent and episode:", "YOUR TASK")
    assert "P1 (top group, eval return 6931):" in telemetry
    assert "foot_contact_left_foot=0.35" in telemetry and "foot_contact_right_foot=0.4" in telemetry
    assert "dt=" not in telemetry and "clip_source" not in telemetry
    # Neutral ids only: no gene id anywhere in what the model reads.
    for c in run["calls"]:
        for gene_id in PARENTS:
            assert gene_id not in c["text"]
    assert "info['x_position']" in visual and "<<" not in visual


def test_visual_frames_in_temporal_order(run):
    lib = run["libs"][("visual", 0)]
    order = lib["image_order"]
    assert lib["n_images"] == 15 and [e["image_index"] for e in order] == list(range(1, 16))
    assert [(e["parent"], e["episode"], e["step"]) for e in order[:4]] == \
        [("P1", 0, 406), ("P1", 0, 418), ("P1", 0, 430), ("P1", 0, 442)]
    frames = first_call(run, "visual", 0)["frames"]
    assert len(frames) == 15 and all(os.path.isfile(f) for f in frames)
    assert frames[0].endswith(os.path.join("gtop_aaa111", "frames", "frame_0001_ep0_step0406.png"))


def test_shuffled_permutes_frames_and_records_truth(run):
    visual_frames = first_call(run, "visual", 0)["frames"]
    for k in range(2):
        lib = run["libs"][("shuffled", k)]
        frames = first_call(run, "shuffled", k)["frames"]
        assert sorted(frames) == sorted(visual_frames) and frames != visual_frames
        order = lib["image_order"]
        assert lib["n_images"] == 15 and lib["shuffle_seed"] == k
        truth = [(e["parent"], e["episode"], e["step"]) for e in order]
        slots = [(e["slot_parent"], e["slot_episode"], e["slot_step"]) for e in order]
        visual_truth = [(e["parent"], e["episode"], e["step"])
                        for e in run["libs"][("visual", 0)]["image_order"]]
        assert slots == visual_truth and sorted(truth) == sorted(visual_truth) and truth != slots
    # Different sample seeds give different permutations; the repair reuses the same images.
    assert first_call(run, "shuffled", 0)["frames"] != first_call(run, "shuffled", 1)["frames"]
    repair = [c for c in run["calls"] if c["mode"] == "shuffled" and c["seed"] == 0 and c["attempt"] == 2]
    assert repair and repair[0]["frames"] == first_call(run, "shuffled", 0)["frames"]


def test_blank_images_are_black_and_shared(run):
    lib = run["libs"][("blank", 0)]
    frames = first_call(run, "blank", 0)["frames"]
    assert lib["n_images"] == len(frames) == 15
    assert len(set(frames)) == 1 and os.listdir(run["out"] / "blank_frames") == ["black_8x6.png"]
    w, h, raw = png_pixels(frames[0])
    assert (w, h) == (FRAME_W, FRAME_H) and not any(raw)
    assert all(e["blank"] for e in lib["image_order"])
    assert [(e["parent"], e["step"]) for e in lib["image_order"]] == \
        [(e["parent"], e["step"]) for e in run["libs"][("visual", 0)]["image_order"]]


def test_text_mode_has_no_images(run):
    for k in range(2):
        lib = run["libs"][("text", k)]
        assert lib["n_images"] == 0 and lib["image_order"] == []
        assert all(c["frames"] == [] for c in run["calls"] if c["mode"] == "text")
        assert all(comp["evidence"].startswith("telemetry") for comp in lib["components"])


def test_validation_rejections_and_repair(run):
    libs = run["libs"]

    def reasons(lib):
        return {r["name"]: r["reason"] for r in lib["rejected"]}
    blank = reasons(libs[("blank", 0)])
    assert "reads action" in blank["low_effort"]
    assert "constant" in blank["always_half"]
    shuffled = reasons(libs[("shuffled", 0)])
    assert "outside [0, 1]" in shuffled["raw_speed"]
    assert shuffled["imported"].startswith("sandbox:")
    assert "reads info other than 'x_position'" in shuffled["speed_info"]   # from the repair round
    assert libs[("shuffled", 0)]["attempts"] == 2 and len(libs[("shuffled", 0)]["components"]) == 4
    # Repair prompt lists every rejection and asks for the missing number.
    repair = libs[("blank", 0)]["repair_request"]
    assert "low_effort: reads action" in repair and "always_half" in repair
    assert "Write exactly 2 NEW components" in repair
    assert libs[("blank", 0)]["attempt_log"][1]["requested"] == 2
    assert len(libs[("blank", 0)]["components"]) == 5
    assert libs[("visual", 0)]["attempts"] == 1 and libs[("visual", 0)]["rejected"] == []
    # Different seeds give different libraries in the same mode, and modes differ.
    names = {key: [c["name"] for c in lib["components"]] for key, lib in libs.items()}
    assert names[("visual", 0)] != names[("visual", 1)]
    assert names[("visual", 0)] != names[("blank", 0)]


def test_dedup_and_copy_flags(run):
    lib = run["libs"][("text", 0)]
    comps = {c["name"]: c for c in lib["components"]}
    assert comps["upright_bonus"]["flags"]["matches_legacy_example"] is True
    assert comps["upright_bonus"]["flags"]["matches_hand"] is False
    assert comps["upright_hand"]["flags"]["matches_hand"] is True
    assert "hand_walker2d:upright" in comps["upright_hand"]["flags"]["matched"]
    assert not any(c["flags"]["matches_hand"] or c["flags"]["matches_legacy_example"]
                   for n, c in comps.items() if n not in ("upright_bonus", "upright_hand"))
    dup = [r for r in lib["rejected"] if r["name"] == "upright_again"]
    assert dup and "same formula as accepted component 'upright_hand'" in dup[0]["reason"]
    s = run["summary"]["per_mode"]
    assert s["text"]["matches_hand_rate"] == pytest.approx(0.2)
    assert s["text"]["matches_legacy_example_rate"] == pytest.approx(0.2)
    assert s["visual"]["matches_hand_rate"] == 0.0


def test_summary(run):
    s = run["summary"]
    assert s["modes"] == list(MODES) and s["samples"] == 2 and s["env"] == "Walker2d-v5"
    for mode in MODES:
        m = s["per_mode"][mode]
        assert m["samples"] == 2 and m["usable"] == 2
        assert m["libraries"] == [f"library_{mode}_s0.json", f"library_{mode}_s1.json"]
        assert m["usable_libraries"] == m["libraries"]
    assert s["per_mode"]["visual"]["mean_valid_components"] == 5.0
    assert s["per_mode"]["shuffled"]["mean_valid_components"] == 4.0
    assert s["per_mode"]["blank"]["repaired"] == 2


def test_usable_libraries_load_in_training_loader(run):
    for path in sorted(run["out"].glob("library_*.json")):
        payload, comps = ma.load_library(str(path), state_only=True)
        assert payload["usable"] and len(comps) >= al.MIN_USABLE
        assert ma.parse_weights("equal", [c.name for c in comps]).shape == (len(comps),)


# --------------------------------------------------------------------------- #
# Failures never crash the loop and never look usable
# --------------------------------------------------------------------------- #
def _small_run(tmp_path, monkeypatch, generate, modes="visual,text"):
    root = make_capture_root(str(tmp_path / "captures"))
    out = tmp_path / "out"
    monkeypatch.setattr(al.MockBackend, "generate", generate)
    rc = al.main(cli_args(root, out, modes=modes, samples=1))
    libs = {m: json.loads((out / f"library_{m}_s0.json").read_text()) for m in modes.split(",")}
    return rc, out, libs


def test_unparseable_responses_give_unusable_libraries(tmp_path, monkeypatch):
    rc, out, libs = _small_run(tmp_path, monkeypatch,
                               lambda self, text, frames, **kw: "I am unable to help with that.")
    assert rc == 1
    for lib in libs.values():
        assert lib["usable"] is False and lib["components"] == [] and lib["attempts"] == 2
        assert all(a["parse_error"] for a in lib["attempt_log"])
        assert "could not be parsed" in lib["repair_request"]
        with pytest.raises(ma.LibraryError, match="no components"):
            ma.load_library(str(out / f"library_{lib['mode']}_s0.json"))
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_mode"]["visual"]["usable"] == 0


def test_backend_errors_are_recorded_and_the_loop_continues(tmp_path, monkeypatch):
    original = al.MockBackend.generate

    def flaky(self, text, frames, **kw):
        if kw["mode"] == "visual":
            raise RuntimeError("CUDA out of memory")
        return original(self, text, frames, **kw)
    rc, _, libs = _small_run(tmp_path, monkeypatch, flaky)
    assert rc == 0
    assert "CUDA out of memory" in libs["visual"]["error"]
    assert libs["visual"]["usable"] is False and libs["visual"]["attempts"] == 0
    assert libs["text"]["usable"] is True


def test_too_few_valid_components_is_not_usable(tmp_path, monkeypatch):
    two = json.dumps({"components": [
        {"name": "level", "description": "d", "evidence": "e",
         "code": "def aux_reward(obs, action, info):\n    return float(np.exp(-np.square(obs[1] / 0.4)))\n"},
        {"name": "Tall Torso", "description": "d", "evidence": "e",
         "code": "def aux_reward(obs, action, info):\n    return float(np.clip(obs[0] - 0.5, 0.0, 1.0))\n"},
    ]})
    rc, out, libs = _small_run(tmp_path, monkeypatch,
                               lambda self, text, frames, **kw: two if kw["attempt"] == 1 else "{}",
                               modes="visual")
    lib = libs["visual"]
    assert rc == 1 and lib["n_valid"] == 2 and lib["usable"] is False
    assert lib["components"] == []
    assert [c["name"] for c in lib["unused_valid_components"]] == ["level", "tall_torso"]
    assert lib["unused_valid_components"][1]["model_name"] == "Tall Torso"


def test_synthetic_states_when_no_states_npz(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"), with_states=False)
    out = tmp_path / "out"
    assert al.main(cli_args(root, out, modes="visual", samples=1)) == 0
    lib = json.loads((out / "library_visual_s0.json").read_text())
    assert lib["validation_states"]["synthetic"] is True
    assert all(c["stats"]["synthetic"] and "parent_means" not in c["stats"] for c in lib["components"])
    assert "no recorded states are available" in lib["prompt"]
    # Without a fitness map the labels fall back to the capture return.
    assert "parent P1 (top group, capture return 6931)" in lib["prompt"]


def test_halfcheetah_v4_prompt_forbids_info(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"), env_id="HalfCheetah-v4")
    out = tmp_path / "out"
    args = cli_args(root, out, modes="text", samples=1)
    args[args.index("Walker2d-v5")] = "HalfCheetah-v4"
    assert al.main(args) == 0
    lib = json.loads((out / "library_text_s0.json").read_text())
    assert "HALFCHEETAH" in lib["prompt"] and "info: do not read it" in lib["prompt"]
    spec = al.ENV_SPECS["HalfCheetah-v4"]
    code = "def aux_reward(obs, action, info):\n    return float(np.tanh(info['x_position']))\n"
    assert "no info entries at reset" in al.static_problem(code, spec)


@pytest.mark.parametrize("change,expect", [
    ({"--top-gene-ids": "gtop_aaa111,missing_gene"}, 2),
    ({"--fitness-map": "MISSING_ENTRY"}, 2),
    ({"--env-id": "HalfCheetah-v4"}, 2),        # telemetry says Walker2d-v5
])
def test_misconfiguration_fails_before_any_model_call(tmp_path, monkeypatch, change, expect):
    root = make_capture_root(str(tmp_path / "captures"))
    args = cli_args(root, tmp_path / "out", modes="visual", samples=1)
    for flag, value in change.items():
        if value == "MISSING_ENTRY":
            fmap = tmp_path / "fm.json"
            fmap.write_text(json.dumps({"gtop_aaa111": 1.0}))
            value = str(fmap)
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args += [flag, value]
    monkeypatch.setattr(al.MockBackend, "generate", lambda *a, **k: pytest.fail("model called"))
    assert al.main(args) == expect


@pytest.mark.parametrize("flag,value", [("--temperature", "0"), ("--n-components", "2"),
                                        ("--modes", "visual,colour"), ("--bottom-gene-ids", ",")])
def test_bad_arguments_exit(tmp_path, flag, value):
    root = make_capture_root(str(tmp_path / "captures"))
    args = cli_args(root, tmp_path / "out")
    args[args.index(flag) + 1] = value
    with pytest.raises(SystemExit) as exc:
        al.main(args)
    assert exc.value.code == 2


def test_missing_frames_fail_loudly(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"))
    shutil.rmtree(os.path.join(root, "gbot_ccc333", "frames"))
    assert al.main(cli_args(root, tmp_path / "out", modes="visual", samples=1)) == 2
    # Text mode needs no frames.
    assert al.main(cli_args(root, tmp_path / "out2", modes="text", samples=1)) == 0


def test_hf_backend_glue_loads_once_and_routes_images(tmp_path, monkeypatch):
    """--backend hf against a stand-in HFObserver (the real one needs torch + a GPU)."""
    calls = []

    class FakeObserver:
        def __init__(self, model_id, revision, dtype="bfloat16", max_new_tokens=512):
            calls.append(("init", model_id, revision, dtype, max_new_tokens))

        def observe(self, system_prompt, user_text, frame_files, mode):
            calls.append(("observe", mode, len(frame_files), os.environ["VLM_OBSERVER_SEED"],
                          os.environ["VLM_OBSERVER_TEMPERATURE"], system_prompt == al.SYSTEM_PROMPT))
            return al.MockBackend().generate(user_text, frame_files, mode="visual", seed=0,
                                             attempt=1, n_requested=5, exclude=[])
    fake = types.ModuleType("behavior_observer")
    fake.HFObserver = FakeObserver
    monkeypatch.setitem(sys.modules, "behavior_observer", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    root = make_capture_root(str(tmp_path / "captures"))
    args = cli_args(root, tmp_path / "out", modes="visual,shuffled,text", samples=2)
    args[args.index("mock")] = "hf"
    assert al.main(args) == 0
    assert calls[0] == ("init", "google/gemma-3-27b-it", "main", "bfloat16", 2048)
    assert sum(c[0] == "init" for c in calls) == 1
    assert [c[1:] for c in calls[1:]] == [
        ("visual", 15, "0", "0.7", True), ("visual", 15, "1", "0.7", True),
        ("visual", 15, "0", "0.7", True), ("visual", 15, "1", "0.7", True),
        ("text", 0, "0", "0.7", True), ("text", 0, "1", "0.7", True)]
    lib = json.loads((tmp_path / "out" / "library_text_s1.json").read_text())
    assert lib["backend"] == "hf" and lib["usable"]


def test_mock_path_imports_no_heavy_dependencies(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"))
    argv = cli_args(root, tmp_path / "out", modes="visual,text", samples=1)
    code = ("import sys; sys.path.insert(0, %r); import aux_library as m; rc = m.main(%r); "
            "bad = [k for k in ('torch', 'transformers', 'PIL', 'gymnasium', 'jax', 'imageio') "
            "if k in sys.modules]; print('HEAVY', bad); sys.exit(3 if bad else rc)"
            % (os.path.join(REPO, "src"), argv))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "HEAVY []" in proc.stdout


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
def code(body):
    return "def aux_reward(obs, action, info):\n    return " + body + "\n"


def test_constants_match_training_loader():
    assert al.LIBRARY_SCHEMA == ma.LIBRARY_SCHEMA
    assert al.NAME_RE.pattern == ma.NAME_RE.pattern
    assert al.MAX_COMPONENTS == ma.MAX_COMPONENTS


@pytest.mark.parametrize("snippet,fragment", [
    (code("float(np.exp(-np.sum(np.square(action))))"), "reads action"),
    ("def aux_reward(obs, action, info):\n    obs[0] = 0.0\n    return float(obs[1])\n", "assigns into"),
    ("def aux_reward(obs, action, info):\n    info['x'] = 1.0\n    return float(obs[1])\n", "assigns into"),
    (code("float(np.tanh(info['x_velocity']))"), "reads info other than"),
    (code("float(len(info))"), "reads info other than"),
    ("import os\n" + code("0.5"), "sandbox:"),
    ("def aux_reward(obs, action, info):\n    s = 0.0\n    for i in range(3):\n        s += obs[i]\n    return s\n",
     "sandbox:"),
])
def test_static_rejections(snippet, fragment):
    assert fragment in al.static_problem(snippet, WALKER)


def test_static_accepts_reset_safe_info():
    assert al.static_problem(code("float(0.5 + 0.5 * np.sin(info['x_position']))"), WALKER) is None
    assert al.static_problem(code('float(np.tanh(obs[8] * info["x_position"]))'), WALKER) is None


def _states_obj(n=200):
    rng = np.random.default_rng(1)
    obs = rng.normal(0, 0.5, (n, 17)).astype(np.float32)
    obs[:, 0] += 1.2
    return al.States(obs, [{"x_position": float(i)} for i in range(n)], ["P1"] * n, False, "test")


@pytest.mark.parametrize("body,fragment", [
    ("0.5", "constant"),
    ("float(obs[0])", "outside [0, 1]"),
    ("float(obs[40])", "NaN/inf"),
    ("float(np.log(obs[1]))", "NaN/inf"),               # NaN for negative pitch
])
def test_runtime_rejections(body, fragment):
    stats = al.runtime_stats(code(body), _states_obj(), act_dim=6)
    assert any(fragment in p for p in al.stats_problems(stats))


def test_runtime_accepts_and_times_out():
    stats = al.runtime_stats(code("float(np.exp(-np.square(obs[1])))"), _states_obj(), act_dim=6)
    assert al.stats_problems(stats) == [] and stats["fail_rate"] == 0.0
    assert 0.0 < stats["min"] <= stats["max"] <= 1.0 and stats["parent_means"]["P1"] == stats["mean"]
    slow = code("float(sum(range(10 ** 8)) > 0)")
    stats = al.runtime_stats(slow, _states_obj(), act_dim=6, budget_sec=0.2)
    assert stats["timed_out"] and any("too slow" in p for p in al.stats_problems(stats))


def test_normalize_code_equivalences():
    a = al.normalize_code(code("float(np.exp(-np.square(obs[1] / 0.3)))"))
    same = [
        "def aux_reward(obs, action, info):\n    p = obs[1] / 0.3\n    return float(np.exp(-np.square(p)))\n",
        code("np.exp(-(obs[1] / 0.3) ** 2)"),
        code("np.float64(np.exp(-np.power(obs[1]/0.3, 2)))"),
        "def aux_reward(obs, action, info):\n    # level torso\n    q = obs[1]\n    z = q / 0.3\n    return float(np.exp(- z ** 2))\n",
    ]
    for snippet in same:
        assert al.normalize_code(snippet) == a, snippet
    assert al.normalize_code(code("float(np.exp(-np.square(obs[1] / 0.4)))")) != a
    assert al.normalize_code(code("float(np.tanh(obs[8] / 4))")) == \
        al.normalize_code(code("float(np.tanh(obs[8] / 4.0))"))
    # Branching bodies are compared with canonical local names.
    b1 = "def aux_reward(obs, action, info):\n    v = obs[8]\n    if v > 1:\n        v = 1.0\n    return float(v)\n"
    b2 = "def aux_reward(obs, action, info):\n    s = obs[8]\n    if s > 1.0:\n        s = 1.0\n    return s\n"
    assert al.normalize_code(b1) == al.normalize_code(b2)


def test_legacy_list_covers_the_copied_formulas():
    legacy = al._norm_index(al.LEGACY_EXAMPLE_CODES)
    for snippet in (code("float(np.tanh(obs[8] / 4.0))"), code("np.exp(-obs[1] ** 2)"),
                    'def aux_reward(obs, action, info):\n    v = float(info["x_velocity"])\n    return float(np.tanh(v / 4))\n'):
        assert al.normalize_code(snippet) in legacy


def test_parse_components_tolerates_fences_and_raw_newlines():
    raw = ('Here you go:\n```json\n{"components": [{"name": "a", "description": "d", "evidence": "e", '
           '"code": "def aux_reward(obs, action, info):\n    return float(obs[1])\n"}]}\n```')
    comps = al.parse_components(raw)
    assert comps[0]["code"].startswith("def aux_reward") and "\n    return" in comps[0]["code"]
    for bad in ("", "no json here", '{"items": []}', '{"components": [}'):
        with pytest.raises(ValueError):
            al.parse_components(bad)


def test_parse_components_ignores_trailing_prose_and_fixes_double_escapes():
    raw = ('{"components": [{"name": "a", "code": "def aux_reward(obs, action, info):\\\\n'
           '    return float(np.exp(-np.square(obs[1])))"}]}\nNote: {braces} in prose.')
    comps = al.parse_components(raw)
    assert "\\n" in comps[0]["code"] and "\n" not in comps[0]["code"]
    fixed = al.clean_code(comps[0]["code"])
    assert al.static_problem(fixed, WALKER) is None and fixed.count("\n") == 2


def test_validator_crash_rejects_only_that_component(monkeypatch):
    ev = al.Evidence(env_id="Walker2d-v5", spec=WALKER, parents=[], states=_states_obj(),
                     template="", telemetry_text="", ranges_text="")
    good = {"name": "level", "code": code("float(np.exp(-np.square(obs[1])))")}
    bad = {"name": "deep", "code": code("float(obs[1])")}
    real = al.static_problem

    def crashes_on_bad(c, spec):
        if "exp" not in c:
            raise RecursionError("too deep")
        return real(c, spec)
    monkeypatch.setattr(al, "static_problem", crashes_on_bad)
    accepted, rejected = [], []
    al.screen_components([bad, good, "not a dict"], ev=ev, n_target=5, attempt=1,
                         accepted=accepted, rejected=rejected, norms={})
    assert [c["name"] for c in accepted] == ["level"]
    assert "validator error: RecursionError" in rejected[0]["reason"]
    assert rejected[1]["reason"] == "component is not a JSON object"


def test_clean_name():
    assert al.clean_name("Upright Torso") == "upright_torso"
    assert al.clean_name("knee-flex__ratio") == "knee_flex_ratio"
    assert al.clean_name("1st_leg") is None and al.clean_name(None) is None
    assert len(al.clean_name("x" * 50)) == 32


def test_select_frames_end_aligned_uniform():
    frames = [{"episode": 0, "step": 400 + 6 * i} for i in range(24)]
    picked = al.select_frames(frames, 12)
    steps = [f["step"] for f in picked]
    assert len(steps) == 12 and steps[-1] == 538 and len(set(np.diff(steps))) == 1
    two_eps = frames + [{"episode": 1, "step": 400 + 6 * i} for i in range(24)]
    picked = al.select_frames(two_eps, 12)
    assert [f["episode"] for f in picked] == [0] * 6 + [1] * 6
    assert picked[5]["step"] == 538 and picked[-1]["step"] == 538


def test_mixed_leg_colours_are_an_error(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"))
    path = os.path.join(root, "gbot_ddd444", "telemetry.json")
    tel = json.loads(open(path).read())
    tel["leg_colors"] = None
    with open(path, "w") as fh:
        json.dump(tel, fh)
    assert al.main(cli_args(root, tmp_path / "out", modes="visual", samples=1)) == 2


@pytest.mark.parametrize("robot", ["walker2d", "halfcheetah"])
def test_templates_hold_no_formula_or_code_examples(robot):
    text = al.load_template(robot)
    assert not re.search(r"np\.\w+\s*\(", text)
    assert "**" not in text and not re.search(r"lambda\s*\w*\s*:", text)
    assert not re.search(r"^\s*(return|if|else)\b", text, re.MULTILINE)   # no code lines
    assert not re.search(r"\b(tanh|exp|clip|sin|cos|sqrt|square|abs|log)\s*\(", text)
    assert not re.search(r"obs\[[\d:]+\]\s*[-+*/]", text)
    assert text.count("def aux_reward(obs, action, info):") == 1
    for placeholder in ("<<INFO>>", "<<STATE_RANGES>>", "<<IMAGES>>", "<<TELEMETRY>>",
                        "<<EVIDENCE_RULE>>", "<<N_COMPONENTS>>"):
        assert placeholder in text


def test_parse_components_tolerates_escaped_single_quote():
    text = '{"components": [{"name": "a", "description": "the walker\\\'s torso", "code": "def aux_reward(obs, action, info):\\n    return 0.5\\n"}]}'
    comps = al.parse_components(text)
    assert comps[0]["description"] == "the walker's torso"


# --------------------------------------------------------------------------- #
# Video input format (video-native models such as LLaVA-NeXT-Video)
# --------------------------------------------------------------------------- #
VIDEO_MODEL = "llava-hf/LLaVA-NeXT-Video-7B-32K-hf"


def _video_args(args):
    args = list(args)
    args[args.index("google/gemma-3-27b-it")] = VIDEO_MODEL
    return args


@pytest.fixture(scope="module")
def video_run(tmp_path_factory):
    """The `run` fixture's 4 modes x 2 samples, mock backend, a video model id (auto -> video)."""
    import copy
    base = tmp_path_factory.mktemp("emit_video")
    root = make_capture_root(str(base / "captures"))
    fmap = base / "fitness.json"
    fmap.write_text(json.dumps({g: v[1] for g, v in PARENTS.items()}))
    out = base / "out"
    calls = []
    original = al.MockBackend.generate

    def recording(self, user_text, frames, **kw):
        calls.append({**copy.deepcopy(kw), "frames": list(frames), "text": user_text})
        return original(self, user_text, frames, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(al.MockBackend, "generate", recording)
        rc = al.main(_video_args(cli_args(root, out, fmap)))
    libs = {(m, k): json.loads((out / f"library_{m}_s{k}.json").read_text())
            for m in MODES for k in range(2)}
    return {"rc": rc, "out": out, "libs": libs, "calls": calls,
            "summary": json.loads((out / "summary.json").read_text())}


def video_call(vrun, mode, seed, attempt=1):
    return next(c for c in vrun["calls"]
                if c["mode"] == mode and c["seed"] == seed and c["attempt"] == attempt)


def clip_arrays(call):
    v = call["video"]
    return al.build_video_request(al.SYSTEM_PROMPT, v["segments"], v["clips"], v["frame_size"],
                                  al.mock_load_frame)


def test_video_format_recorded_and_auto_detected(video_run, run):
    assert video_run["rc"] == 0
    for lib in video_run["libs"].values():
        assert lib["input_format"] == "video" and lib["usable"] and lib["model_id"] == VIDEO_MODEL
    s = video_run["summary"]
    assert s["input_format"] == "video" and s["input_format_requested"] == "auto"
    assert "model id contains 'video'" in s["input_format_reason"]
    assert s["video_frame_size"] == [FRAME_W, FRAME_H] and "<video>" in s["video_chat_template"]
    # The image run (Gemma id) stays in the image format.
    assert all(lib["input_format"] == "images" and lib["n_videos"] == 0 and lib["videos"] == []
               for lib in run["libs"].values())
    assert run["summary"]["input_format"] == "images" and run["summary"]["video_chat_template"] is None


def test_video_labels_and_identical_text(video_run, run):
    libs = video_run["libs"]
    visual = libs[("visual", 0)]["prompt"]
    for label in (
        "  Video 1: parent P1 (top group, eval return 6931), 4 frames, env steps 406-442 every 12 steps\n",
        "  Video 2: parent P2 (top group, eval return 5000), 4 frames, env steps 400-418 every 6 steps\n",
        "  Video 3: parent P3 (bottom group, eval return 800), 3 frames, env steps 50-62 every 6 steps\n",
        "  Video 4: parent P4 (bottom group, eval return 120), 4 frames, episode 0 env steps 106-118 "
        "every 12 steps; episode 1 env steps 206-218 every 12 steps\n",
    ):
        assert label in visual
    assert "You are given 4 videos, one per parent, each placed right after its label below." in visual
    assert "red = left leg" in visual and "video numbers show the difference" in visual
    assert "Images 1-4" not in visual and "image numbers" not in visual
    # visual / blank / shuffled: byte-identical text and segments, for every sample.
    for k in range(2):
        segs = video_call(video_run, "visual", k)["video"]["segments"]
        for mode in ("blank", "shuffled"):
            assert libs[(mode, k)]["prompt"] == visual
            assert libs[(mode, k)]["prompt_hash"] == libs[("visual", 0)]["prompt_hash"]
            assert video_call(video_run, mode, k)["video"]["segments"] == segs
    # Telemetry and state ranges are the image run's, byte for byte.
    def block(prompt, start, end):
        return prompt[prompt.index(start):prompt.index(end)]
    image_visual = run["libs"][("visual", 0)]["prompt"]
    for start, end in (("Telemetry per parent and episode:", "YOUR TASK"),
                       ("Values seen in the states", "THE EVIDENCE")):
        assert block(visual, start, end) == block(image_visual, start, end)
    for c in video_run["calls"]:
        for gene_id in PARENTS:
            assert gene_id not in c["text"]


def test_video_text_mode_differs_from_image_text_mode_only_in_the_no_visuals_line(video_run, run):
    video_text = video_run["libs"][("text", 0)]["prompt"]
    image_text = run["libs"][("text", 0)]["prompt"]
    diff = [(a, b) for a, b in zip(image_text.splitlines(), video_text.splitlines()) if a != b]
    assert len(image_text.splitlines()) == len(video_text.splitlines())
    assert diff == [("IMAGES", "VIDEOS"),
                    ("No images are available for this request: the rendered frames are",
                     "No videos are available for this request: the rendered frames are")]
    call = video_call(video_run, "text", 0)
    assert call["frames"] == [] and call["video"]["clips"] == [] and call["video"]["frame_size"] is None
    assert call["video"]["segments"] == [video_text]
    messages, clips = clip_arrays(call)
    assert clips == [] and [i["type"] for i in messages[1]["content"]] == ["text"]
    lib = video_run["libs"][("text", 0)]
    assert lib["n_videos"] == 0 and lib["videos"] == [] and lib["video_offsets"] is None
    assert all(comp["evidence"].startswith("telemetry") for comp in lib["components"])


def test_video_messages_put_each_video_after_its_label(video_run):
    for mode in ("visual", "blank", "shuffled"):
        call = video_call(video_run, mode, 0)
        messages, clips = clip_arrays(call)
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == [{"type": "text", "text": al.SYSTEM_PROMPT}]
        content = messages[1]["content"]
        assert [i["type"] for i in content] == ["text", "video"] * 4 + ["text"]
        for k in range(4):
            label = call["video"]["clips"][k]["label"]
            assert label.startswith(f"  Video {k + 1}: parent P{k + 1} ")
            assert content[2 * k]["text"].endswith(label + "\n")
        assert "".join(i["text"] for i in content if i["type"] == "text") == call["text"]
        prompt = al.render_video_chat(messages)
        al.check_video_prompt(prompt, [c["label"] for c in call["video"]["clips"]])
        assert prompt.startswith("<<SYS>>\n" + al.SYSTEM_PROMPT + "\n<</SYS>>\n\n[INST] ")
        assert prompt.endswith(" [/INST]") and prompt.count("<video>") == 4 and "<image>" not in prompt
        assert video_run["libs"][(mode, 0)]["attempt_log"][0]["request"] == {
            "n_videos": 4, "video_shapes": [[4, FRAME_H, FRAME_W, 3]] * 2 + [[3, FRAME_H, FRAME_W, 3],
                                                                          [4, FRAME_H, FRAME_W, 3]]}


def test_video_clips_per_mode(video_run, run):
    root = os.path.dirname(os.path.dirname(os.path.dirname(video_call(video_run, "visual", 0)["frames"][0])))
    _, visual = clip_arrays(video_call(video_run, "visual", 0))
    # visual: one clip per parent, that parent's frames in temporal order.
    for k, (gene_id, (_, _, frames)) in enumerate(PARENTS.items()):
        picked = al.select_frames([{"episode": e, "step": s, "i": i} for i, (e, s) in enumerate(frames)], 4)
        want = [al.png_decode(os.path.join(root, gene_id, "frames", f"frame_{f['i']:04d}_ep{f['episode']}_step{f['step']:04d}.png"))
                for f in picked]
        assert visual[k].dtype == np.uint8 and np.array_equal(visual[k], np.stack(want))
    for k in range(2):
        _, blank = clip_arrays(video_call(video_run, "blank", k))
        assert [b.shape for b in blank] == [v.shape for v in visual] and not any(b.any() for b in blank)
        call = video_call(video_run, "shuffled", k)
        _, shuffled = clip_arrays(call)
        lib = video_run["libs"][("shuffled", k)]
        assert [s.shape for s in shuffled] == [v.shape for v in visual]
        assert any(not np.array_equal(s, v) for s, v in zip(shuffled, visual))
        # Slot for slot the image path's permutation: clip frames = the files image_order names.
        flat = np.concatenate(shuffled)
        for i, entry in enumerate(lib["image_order"]):
            assert np.array_equal(flat[i], al.png_decode(os.path.join(root, *_gene_and_file(entry, lib))))
        # Same permutation and truth record as the image format for the same seed.
        assert lib["image_order"] == run["libs"][("shuffled", k)]["image_order"]
        image_root = str(run["root"])
        assert [os.path.relpath(f, root) for f in call["frames"]] == \
            [os.path.relpath(f, image_root) for f in first_call(run, "shuffled", k)["frames"]]
    assert video_call(video_run, "shuffled", 0)["frames"] != video_call(video_run, "shuffled", 1)["frames"]


def _gene_and_file(entry, lib):
    return lib["parents"][entry["parent"]]["gene_id"], entry["file"]


def test_video_records(video_run):
    for mode in ("visual", "blank", "shuffled"):
        lib = video_run["libs"][(mode, 0)]
        assert lib["n_videos"] == 4 and lib["n_images"] == 15 and lib["video_frame_size"] == [FRAME_W, FRAME_H]
        assert [v["image_indices"] for v in lib["videos"]] == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11],
                                                               [12, 13, 14, 15]]
        assert [(v["video_index"], v["parent"], v["role"], v["n_frames"]) for v in lib["videos"]] == \
            [(1, "P1", "top", 4), (2, "P2", "top", 4), (3, "P3", "bottom", 3), (4, "P4", "bottom", 4)]
        for video, offset in zip(lib["videos"], lib["video_offsets"]):
            assert lib["prompt"][:offset].endswith("  " + video["label"] + "\n")
        if mode == "blank":
            assert all(e["blank"] for e in lib["image_order"])


def test_video_repair_round_resends_the_same_videos(video_run):
    first, repair = video_call(video_run, "shuffled", 0), video_call(video_run, "shuffled", 0, attempt=2)
    lib = video_run["libs"][("shuffled", 0)]
    assert repair["video"]["clips"] == first["video"]["clips"]
    assert repair["video"]["segments"][:-1] == first["video"]["segments"][:-1]
    assert repair["video"]["segments"][-1] == first["video"]["segments"][-1] + lib["repair_request"]
    assert "".join(repair["video"]["segments"]) == repair["text"]


def test_video_mock_path_imports_no_heavy_dependencies(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"))
    argv = _video_args(cli_args(root, tmp_path / "out", modes="visual,blank,shuffled,text", samples=1))
    code = ("import sys; sys.path.insert(0, %r); import aux_library as m; rc = m.main(%r); "
            "bad = [k for k in ('torch', 'transformers', 'PIL', 'jinja2', 'gymnasium', 'jax', 'imageio') "
            "if k in sys.modules]; print('HEAVY', bad); sys.exit(3 if bad else rc)"
            % (os.path.join(REPO, "src"), argv))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "HEAVY []" in proc.stdout and "input format: video" in proc.stdout
    lib = json.loads((tmp_path / "out" / "library_visual_s0.json").read_text())
    assert lib["input_format"] == "video" and lib["n_videos"] == 4


def test_explicit_input_format_overrides_auto(tmp_path):
    root = make_capture_root(str(tmp_path / "captures"))
    assert al.main(cli_args(root, tmp_path / "v", modes="visual", samples=1,
                            extra=["--input-format", "video"])) == 0
    lib = json.loads((tmp_path / "v" / "library_visual_s0.json").read_text())
    assert lib["model_id"] == "google/gemma-3-27b-it" and lib["input_format"] == "video"
    assert al.main(_video_args(cli_args(root, tmp_path / "i", modes="visual", samples=1,
                                        extra=["--input-format", "images"]))) == 0
    lib = json.loads((tmp_path / "i" / "library_visual_s0.json").read_text())
    assert lib["input_format"] == "images" and lib["n_videos"] == 0 and "Images 1-4" in lib["prompt"]
    with pytest.raises(SystemExit):
        al.main(cli_args(root, tmp_path / "x", extra=["--input-format", "gif"]))


def test_resolve_input_format():
    def archs(*names):
        return lambda model_id, revision: list(names)

    def never(model_id, revision):
        raise AssertionError("config read")
    assert al.resolve_input_format("auto", VIDEO_MODEL, "hf", get_architectures=never)[0] == "video"
    assert al.resolve_input_format("auto", "Org/My-VIDEO-model", "mock", get_architectures=never)[0] == "video"
    assert al.resolve_input_format("auto", "google/gemma-3-27b-it", "mock", get_architectures=never)[0] == "images"
    fmt, why = al.resolve_input_format("auto", "org/clip7b", "hf",
                                       get_architectures=archs("LlavaNextVideoForConditionalGeneration"))
    assert fmt == "video" and "LlavaNextVideoForConditionalGeneration" in why
    assert al.resolve_input_format("auto", "google/gemma-3-27b-it", "hf",
                                   get_architectures=archs("Gemma3ForConditionalGeneration"))[0] == "images"
    fmt, why = al.resolve_input_format("auto", "google/gemma-3-27b-it", "hf",
                                       get_architectures=lambda m, r: None)
    assert fmt == "images" and "unreadable" in why
    assert al.resolve_input_format("images", VIDEO_MODEL, "hf", get_architectures=never) == ("images", "requested")
    assert al.resolve_input_format("video", "google/gemma-3-27b-it", "hf", get_architectures=never)[0] == "video"
    fmt, why = al.resolve_input_format("auto", "facebook/Perception-LM-8B", "hf",
                                       get_architectures=archs("PerceptionLMForConditionalGeneration"))
    assert fmt == "video" and "PerceptionLMForConditionalGeneration" in why

    def broken(model_id, revision):
        raise OSError("offline and not cached")
    with pytest.raises(al.EmitError, match="pass --input-format"):
        al.resolve_input_format("auto", "org/model", "hf", get_architectures=broken)


def test_model_architectures_reads_a_local_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["LlavaNextVideoForConditionalGeneration"]}))
    assert al.model_architectures(str(tmp_path), "main") == ["LlavaNextVideoForConditionalGeneration"]
    assert al.resolve_input_format("auto", str(tmp_path), "hf")[0] == "video"


def test_sampling_from_env_matches_hfobserver():
    assert al.sampling_from_env({}) == ({"do_sample": False}, None)
    assert al.sampling_from_env({"VLM_OBSERVER_TEMPERATURE": "0.0", "VLM_OBSERVER_SEED": "3"}) == \
        ({"do_sample": False}, None)
    assert al.sampling_from_env({"VLM_OBSERVER_TEMPERATURE": "0.7", "VLM_OBSERVER_TOP_P": "0.95",
                                 "VLM_OBSERVER_SEED": "3"}) == \
        ({"do_sample": True, "temperature": 0.7, "top_p": 0.95}, 3)
    assert al.sampling_from_env({"VLM_OBSERVER_TEMPERATURE": "0.5", "VLM_OBSERVER_SEED": "x"})[1] is None


def _png_with_filters(img, filters):
    """8-bit PNG of img (H, W, C) with the given filter type per row (all 5 PNG filters)."""
    h, w, c = img.shape
    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    flat = img.reshape(h, w * c).astype(int)
    raw = b""
    for y in range(h):
        kind, cur = filters[y % len(filters)], flat[y]
        prev = flat[y - 1] if y else np.zeros(w * c, int)
        left = np.concatenate([np.zeros(c, int), cur[:-c]])
        upleft = np.concatenate([np.zeros(c, int), prev[:-c]])
        if kind == 0:
            pred = np.zeros_like(cur)
        elif kind == 1:
            pred = left
        elif kind == 2:
            pred = prev
        elif kind == 3:
            pred = (left + prev) // 2
        else:
            pa, pb, pc = np.abs(prev - upleft), np.abs(left - upleft), np.abs(left + prev - 2 * upleft)
            pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, upleft))
        raw += bytes([kind]) + bytes(((cur - pred) % 256).astype(np.uint8))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_png_decode_all_filters_and_colour_types(tmp_path, channels):
    rng = np.random.default_rng(channels)
    img = rng.integers(0, 256, (11, 7, channels)).astype(np.uint8)
    path = tmp_path / "f.png"
    path.write_bytes(_png_with_filters(img, [0, 1, 2, 3, 4]))
    rgb = img[:, :, :3] if channels >= 3 else np.repeat(img[:, :, :1], 3, axis=2)
    assert np.array_equal(al.png_decode(str(path)), rgb)
    path.write_bytes(al.png_bytes(5, 4, (9, 8, 7)))
    assert np.array_equal(al.png_decode(str(path)), np.full((4, 5, 3), (9, 8, 7), np.uint8))


def test_png_decode_matches_pillow(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(0)
    img = np.clip(np.cumsum(rng.integers(-9, 10, (40, 33, 3)), axis=1) + 128, 0, 255).astype(np.uint8)
    path = tmp_path / "p.png"
    Image.fromarray(img).save(path)
    assert np.array_equal(al.png_decode(str(path)), img)


def test_resize_nearest_and_frame_size(tmp_path):
    frame = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    assert al.resize_nearest(frame, (8, 6)) is frame
    assert al.resize_nearest(frame, (4, 3)).shape == (3, 4, 3)
    assert np.array_equal(al.resize_nearest(frame, (16, 12))[::2, ::2], frame)
    parents = []
    for i, size in enumerate([(8, 6), (8, 6), (5, 5)]):
        path = tmp_path / f"{i}.png"
        path.write_bytes(al.png_bytes(*size))
        parents.append(al.Parent(f"P{i}", f"g{i}", "top", "", {}, [{"episode": 0, "step": 0, "path": str(path)}]))
    assert al.video_frame_size(parents) == (8, 6)
    # A clip with an odd-sized frame is brought to the common size.
    clips = al.plan_clips(parents, [f["path"] for p in parents for f in p.frames], ["  a", "  b", "  c"])
    _, videos = al.build_video_request("s", ["x  a\n", "\n  b\n", "\n  c\n", "end"], clips, (8, 6),
                                       al.mock_load_frame)
    assert [v.shape for v in videos] == [(1, 6, 8, 3)] * 3


def test_build_video_request_refuses_bad_layouts():
    clips = [{"video_index": 1, "label": "  Video 1: x", "paths": ["p"]}]
    load = lambda path, size: np.zeros((size[1], size[0], 3), np.uint8)   # noqa: E731
    messages, videos = al.build_video_request("s", ["head\n  Video 1: x\n", "tail"], clips, (4, 2), load)
    assert [i["type"] for i in messages[1]["content"]] == ["text", "video", "text"]
    assert videos[0].shape == (1, 2, 4, 3)
    with pytest.raises(al.EmitError, match="one more segment"):
        al.build_video_request("s", ["head\n  Video 1: x\n"], clips, (4, 2), load)
    with pytest.raises(al.EmitError, match="would not follow its label"):
        al.build_video_request("s", ["head", "  Video 1: x\ntail"], clips, (4, 2), load)
    with pytest.raises(al.EmitError, match="literal token"):
        al.build_video_request("s", ["see <video>\n  Video 1: x\n", "tail"], clips, (4, 2), load)
    with pytest.raises(al.EmitError, match="must be uint8"):
        al.build_video_request("s", ["head\n  Video 1: x\n", "tail"], clips, (4, 2),
                               lambda path, size: np.zeros((3, 3, 3), np.uint8))


def test_check_video_prompt_and_token_runs():
    good = "[INST] a\n  V1\n<video>\n  V2\n<video>\nend [/INST]"
    al.check_video_prompt(good, ["  V1", "  V2"])
    with pytest.raises(al.EmitError, match="1 <video> tokens for 2 videos"):
        al.check_video_prompt("x  V1\n<video>  V2\n", ["  V1", "  V2"])
    with pytest.raises(al.EmitError, match="not right after its label"):
        al.check_video_prompt("<video>  V1\n<video>", ["  V1", "  V2"])
    with pytest.raises(al.EmitError, match="contains <image>"):
        al.check_video_prompt("<image>  V1\n<video>", ["  V1"])
    v = 32000
    assert al.video_token_runs([1, v, v, 5, v, v, v, v, 6, v], v) == [2, 4, 1]
    assert al.check_video_token_runs([288, 288, 432], [2, 2, 3]) == 144
    assert al.check_video_token_runs([], []) is None
    with pytest.raises(al.EmitError, match="runs of video tokens"):
        al.check_video_token_runs([288], [2, 2])           # a dropped or merged video
    with pytest.raises(al.EmitError, match="different tokens per frame"):
        al.check_video_token_runs([288, 288], [2, 3 * 2])  # every video expanded like the first
    with pytest.raises(al.EmitError, match="not multiples"):
        al.check_video_token_runs([289], [2])


def test_video_chat_template_renders_like_render_video_chat():
    """The jinja template (as transformers compiles it) equals the python mirror."""
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(al.VIDEO_CHAT_TEMPLATE)
    messages = [{"role": "system", "content": [{"type": "text", "text": "sys {{ x }} 'q'\n"}]},
                {"role": "user", "content": [{"type": "text", "text": "a\n  Video 1: P1\n"}, {"type": "video"},
                                             {"type": "text", "text": "\n  Video 2: P2\n"}, {"type": "video"},
                                             {"type": "text", "text": "\n\n{% end %}\n"}]}]
    rendered = template.render(messages=messages, add_generation_prompt=True, bos_token="<s>")
    assert rendered == al.render_video_chat(messages)
    assert rendered.count("<video>") == 2 and not rendered.startswith("<s>")


# --- HFVideoObserver against stand-in torch / transformers modules ---------- #
_SHIPPED_32K = "shipped LLaVA-NeXT-Video-7B-32K template"


def _render_shipped_32k(messages):
    """llava-hf/LLaVA-NeXT-Video-7B-32K-hf chat_template.json: images first, video items dropped."""
    out = ""
    for m in messages:
        if m["role"] == "system":
            out += "<<SYS>>\n" + m["content"][0]["text"] + "\n<</SYS>>\n\n"
        elif m["role"] == "user":
            out += "[INST] " + "".join("<image>\n" for i in m["content"] if i["type"] == "image")
            out += "".join(i["text"] for i in m["content"] if i["type"] == "text") + " [/INST]"
    return out


class _FakeBatch(dict):
    def to(self, device):
        self["moved_to"] = device
        return self


class _FakeTokenizer:
    bos_token_id, eos_token_id, pad_token_id, unk_token_id = 1, 2, 2, 0

    def __init__(self, reply):
        self.reply = reply

    def convert_tokens_to_ids(self, token):
        return {"<video>": 32000, "<image>": 32001}.get(token, 0)

    def decode(self, ids, skip_special_tokens=False):
        assert list(ids) == [7, 8, 9] and skip_special_tokens
        return self.reply


class _FakeProcessor:
    video_token, image_token = "<video>", "<image>"

    def __init__(self, reply, shipped=_render_shipped_32k):
        self.tokenizer, self.video_processor, self.shipped = _FakeTokenizer(reply), object(), shipped
        self.template_calls, self.calls = [], []

    def apply_chat_template(self, messages, chat_template=None, add_generation_prompt=False, tokenize=True):
        assert add_generation_prompt is True and tokenize is False
        self.template_calls.append(chat_template)
        if chat_template is None:
            return self.shipped(messages)
        assert chat_template == al.VIDEO_CHAT_TEMPLATE
        return al.render_video_chat(messages)

    def __call__(self, text=None, videos=None, return_tensors=None):
        assert return_tensors == "pt" and isinstance(text, list) and len(text) == 1
        self.calls.append({"text": text[0], "videos": videos})
        ids, clips = [1], iter(videos or [])
        for k, part in enumerate(text[0].split("<video>")):
            if k:
                ids += [32000] * (len(next(clips)) * 144)   # 144 tokens per frame, like the real one
            ids += [100] * len(part)
        batch = _FakeBatch(input_ids=np.array([ids]), attention_mask=np.ones((1, len(ids)), int))
        if videos:
            batch["pixel_values_videos"] = np.stack(videos)
        return batch


def _fake_heavy_modules(version, reply, *, shipped=_render_shipped_32k, has_class=True, context=32768,
                        video_token_index=32000):
    log = {"seeds": [], "generate": [], "from_pretrained": [], "processors": []}
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float16, torch.float32 = "bf16", "fp16", "fp32"
    torch.__version__ = "fake"
    torch.manual_seed = lambda s: log["seeds"].append(s)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None)
    import contextlib
    torch.inference_mode = contextlib.nullcontext

    class Model:
        config = types.SimpleNamespace(text_config=types.SimpleNamespace(max_position_embeddings=context))
        device = "cuda:0"

        def eval(self):
            return self

        def generate(self, **kwargs):
            log["generate"].append({k: v for k, v in kwargs.items()
                                    if k not in ("input_ids", "attention_mask", "pixel_values_videos")})
            log["generate"][-1]["videos_shape"] = getattr(kwargs.get("pixel_values_videos"), "shape", None)
            return np.concatenate([kwargs["input_ids"], [[7, 8, 9]]], axis=1)

    class ModelClass:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            log["from_pretrained"].append((model_id, kwargs))
            return Model()

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            proc = _FakeProcessor(reply, shipped)
            log["processors"].append(proc)
            return proc

    class AutoConfig:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            return types.SimpleNamespace(architectures=["LlavaNextVideoForConditionalGeneration"],
                                         video_token_index=video_token_index)
    tf = types.ModuleType("transformers")
    tf.__version__, tf.AutoProcessor, tf.AutoConfig = version, AutoProcessor, AutoConfig
    if has_class:
        tf.LlavaNextVideoForConditionalGeneration = ModelClass
    return {"torch": torch, "transformers": tf}, log


@pytest.mark.parametrize("version,dtype_kw", [("5.22.2", "dtype"), ("4.57.1", "dtype"), ("4.49.0", "torch_dtype")])
def test_hf_video_observer_call_shapes(tmp_path, monkeypatch, version, dtype_kw):
    reply = al.MockBackend().generate("t", [], mode="visual", seed=0, attempt=1, n_requested=5, exclude=[])
    modules, log = _fake_heavy_modules(version, reply)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(al.HFVideoObserver, "load_frame", staticmethod(al.mock_load_frame))
    root = make_capture_root(str(tmp_path / "captures"))
    args = _video_args(cli_args(root, tmp_path / "out", modes="visual,shuffled,text", samples=2,
                                extra=["--max-new-tokens", "64"]))
    args[args.index("mock")] = "hf"
    args[args.index("--max-frames-per-parent") + 1] = "3"     # equal clip lengths, as the real run
    assert al.main(args) == 0
    model_id, kwargs = log["from_pretrained"][0]
    assert len(log["from_pretrained"]) == 1 and model_id == VIDEO_MODEL
    assert kwargs == {"revision": "main", "device_map": "auto", dtype_kw: "bf16"}
    proc = log["processors"][0]
    # Load-time check rendered the shipped template; every request used VIDEO_CHAT_TEMPLATE.
    assert proc.template_calls[0] is None and set(proc.template_calls[3:]) == {al.VIDEO_CHAT_TEMPLATE}
    visual = [c for c in proc.calls if c["videos"]]
    text = [c for c in proc.calls if not c["videos"]]
    assert len(visual) == 4 and len(text) == 2            # 2 modes x 2 samples, 2 text samples
    for c in visual:
        assert [v.shape for v in c["videos"]] == [(3, FRAME_H, FRAME_W, 3)] * 4
        assert all(v.dtype == np.uint8 for v in c["videos"]) and c["text"].count("<video>") == 4
    assert all(c["text"].count("<video>") == 0 for c in text)
    gen = log["generate"][0]
    assert gen == {"do_sample": True, "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 64,
                   "pad_token_id": 2, "moved_to": "cuda:0", "videos_shape": (4, 3, FRAME_H, FRAME_W, 3)}
    assert log["seeds"] == [0, 1, 0, 1, 0, 1]             # sample seed, per request, as HFObserver
    lib = json.loads((tmp_path / "out" / "library_visual_s1.json").read_text())
    assert lib["usable"] and lib["backend"] == "hf" and lib["input_format"] == "video"
    req = lib["attempt_log"][0]["request"]
    assert req["video_tokens_per_video"] == [432] * 4 and req["video_tokens_per_frame"] == 144
    assert req["frames_per_video"] == [3] * 4 and req["seed"] == 1 and req["new_tokens"] == 3
    text_lib = json.loads((tmp_path / "out" / "library_text_s0.json").read_text())
    assert text_lib["usable"] and text_lib["attempt_log"][0]["request"]["video_tokens_per_video"] == []
    info = json.loads((tmp_path / "out" / "summary.json").read_text())["backend_info"]
    assert info["model_class"] == "LlavaNextVideoForConditionalGeneration" and info["transformers_version"] == version
    assert info["shipped_chat_template_renders_video"] is False and info["video_token_id"] == 32000


def test_hf_video_observer_greedy_seeds_nothing(tmp_path, monkeypatch):
    reply = al.MockBackend().generate("t", [], mode="visual", seed=0, attempt=1, n_requested=5, exclude=[])
    modules, log = _fake_heavy_modules("5.22.2", reply)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    obs = al.HFVideoObserver(VIDEO_MODEL, "main", max_new_tokens=8)
    monkeypatch.setenv("VLM_OBSERVER_TEMPERATURE", "0")
    monkeypatch.setenv("VLM_OBSERVER_SEED", "5")
    assert obs.observe("sys", ["just text"], [], None) == reply
    assert log["generate"][0]["do_sample"] is False and "temperature" not in log["generate"][0]
    assert log["seeds"] == [] and log["generate"][0]["videos_shape"] is None


@pytest.mark.parametrize("change,message", [
    ({"has_class": False}, "has no LlavaNextVideoForConditionalGeneration"),
    ({"shipped": lambda messages: "USER: " + messages[-1]["content"][0]["text"] + " ASSISTANT:"},
     "VIDEO_CHAT_TEMPLATE renders"),
    ({"video_token_index": 31999}, "but 31999 in the config"),
])
def test_hf_video_observer_refuses_mismatched_models(monkeypatch, change, message):
    modules, _ = _fake_heavy_modules("5.22.2", "{}", **change)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(RuntimeError, match=message):
        al.HFVideoObserver(VIDEO_MODEL, "main")


def test_hf_video_observer_refuses_a_prompt_beyond_the_context(monkeypatch, tmp_path):
    modules, log = _fake_heavy_modules("5.22.2", "{}", context=100)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    obs = al.HFVideoObserver(VIDEO_MODEL, "main", max_new_tokens=50)
    with pytest.raises(RuntimeError, match="exceeds the 100-token context"):
        obs.observe("sys", ["x" * 80], [], None)
    assert log["generate"] == []


class _FrameSamplingProcessor(_FakeProcessor):
    """Keeps every other frame, with proportionally fewer video tokens (do_sample_frames-like)."""

    def __call__(self, text=None, videos=None, return_tensors=None):
        return super().__call__(text=text, videos=[v[::2] for v in videos] if videos else videos,
                                return_tensors=return_tensors)


def test_hf_video_observer_refuses_a_processor_that_drops_frames(monkeypatch):
    modules, log = _fake_heavy_modules("5.22.2", "{}")
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(al.HFVideoObserver, "load_frame",
                        staticmethod(lambda path, size: np.zeros((size[1], size[0], 3), np.uint8)))
    obs = al.HFVideoObserver(VIDEO_MODEL, "main", max_new_tokens=8)
    clips = [{"video_index": 1, "label": "  Video 1: x", "paths": ["a", "b", "c", "d"]}]
    obs.processor.__class__ = _FrameSamplingProcessor
    # 2 of 4 frames -> 288 tokens = 72 per frame: the token-run check alone would accept it.
    with pytest.raises(RuntimeError, match="frames were dropped, sampled or merged"):
        obs.observe("sys", ["head\n  Video 1: x\n", "tail"], clips, (4, 2))
    assert log["generate"] == []
    obs.processor.__class__ = _FakeProcessor
    obs.observe("sys", ["head\n  Video 1: x\n", "tail"], clips, (4, 2))
    assert obs.last_request_info["pixel_values_videos_shape"] == [1, 4, 2, 4, 3]
    assert obs.last_request_info["video_tokens_per_video"] == [4 * 144]


def test_hf_video_format_needs_equal_clip_lengths(tmp_path, monkeypatch):
    monkeypatch.setattr(al, "HFVideoObserver", lambda *a, **k: pytest.fail("model loaded"))
    root = make_capture_root(str(tmp_path / "captures"))
    args = _video_args(cli_args(root, tmp_path / "out", modes="visual,text", samples=1))
    args[args.index("mock")] = "hf"
    assert al.main(args) == 2                                  # P3 has 3 frames, the others 4


# --- Perception-LM: its own chat template, one clip per request -------------- #
PLM_MODEL = "facebook/Perception-LM-8B"
PLM_BOS = "<|begin_of_text|>"


def _jinja_env():
    """A jinja environment configured like transformers' chat template compiler."""
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    return env


def _render_shipped_plm(messages):
    return _jinja_env().from_string(al.PLM_CHAT_TEMPLATE).render(
        messages=messages, add_generation_prompt=True, bos_token=PLM_BOS)


def test_plm_chat_template_renders_like_render_plm_chat():
    """The shipped Perception-LM template (as transformers compiles it) equals the python mirror."""
    cases = [
        [{"role": "system", "content": "  sys {{ x }} 'q'\n"},
         {"role": "user", "content": [{"type": "text", "text": "intro\nVideo of 3 frames:\n"}, {"type": "video"},
                                      {"type": "text", "text": "\nQuestion: q?\nA. a\n"}]}],
        [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "only text"}]}],
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": " t "}, {"type": "video"}]}],
    ]
    for messages in cases:
        assert _render_shipped_plm(messages) == al.render_plm_chat(messages, PLM_BOS)
    first = _render_shipped_plm(cases[0])
    assert first == (PLM_BOS + "<|start_header_id|>system<|end_header_id|>\n\nsys {{ x }} 'q'<|eot_id|>"
                     "<|start_header_id|>user<|end_header_id|>\n\n<|video|>intro\nVideo of 3 frames:"
                     "Question: q?\nA. a<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    assert al.PLM_DEFAULT_SYSTEM in _render_shipped_plm(cases[2])
    assert "<|image|><|video|>t<|eot_id|>" in _render_shipped_plm(cases[2])


def test_plm_messages_layout():
    msgs = [{"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {"role": "user", "content": [{"type": "text", "text": "head\n  V: x\n"}, {"type": "video"},
                                         {"type": "text", "text": "\ntail"}]}]
    assert al.plm_messages(msgs) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "head\n  V: x\n\ntail"}]}]
    text_only = [msgs[0], {"role": "user", "content": [{"type": "text", "text": "t"}]}]
    assert al.plm_messages(text_only)[1]["content"] == [{"type": "text", "text": "t"}]
    two = [msgs[0], {"role": "user", "content": msgs[1]["content"] + [{"type": "video"}]}]
    with pytest.raises(al.EmitError, match="one clip per request"):
        al.plm_messages(two)
    with pytest.raises(al.EmitError, match="unsupported content types"):
        al.plm_messages([msgs[0], {"role": "user", "content": [{"type": "image"}]}])
    prompt = al.render_plm_chat(al.plm_messages(msgs), PLM_BOS)
    al.check_plm_prompt(prompt, 1)
    with pytest.raises(al.EmitError, match=re.escape("2 <|video|> tokens")):
        al.check_plm_prompt(prompt.replace("<|video|>", "<|video|><|video|>"), 1)
    with pytest.raises(al.EmitError, match="does not open the user turn"):
        al.check_plm_prompt(prompt.replace("<|video|>head", "head<|video|>"), 1)
    with pytest.raises(al.EmitError, match=re.escape("contains <|image|>")):
        al.check_plm_prompt(prompt.replace("tail", "tail<|image|>"), 1)


class _FakePLMTokenizer:
    bos_token, bos_token_id, eos_token_id, pad_token_id, unk_token_id = PLM_BOS, 128000, 128009, None, None
    IDS = {"<|video|>": 128003, "<|image|>": 128002, PLM_BOS: 128000}

    def __init__(self, reply):
        self.reply = reply

    def convert_tokens_to_ids(self, token):
        return self.IDS.get(token)

    def decode(self, ids, skip_special_tokens=False):
        assert list(ids) == [7, 8, 9] and skip_special_tokens
        return self.reply


class PerceptionLMProcessor:     # the class name is what HFVideoObserver checks
    video_token, image_token = "<|video|>", "<|image|>"
    tokens_per_frame = 256          # (448 / 14 / 2) ** 2, as the real processor

    def __init__(self, reply, shipped=None):
        self.tokenizer, self.video_processor = _FakePLMTokenizer(reply), object()
        self.shipped = shipped or _render_shipped_plm
        self.template_calls, self.calls = [], []

    def apply_chat_template(self, messages, chat_template=None, add_generation_prompt=False, tokenize=True):
        assert add_generation_prompt is True and tokenize is False and chat_template is None
        self.template_calls.append(chat_template)
        return self.shipped(messages)

    def __call__(self, text=None, videos=None, return_tensors=None, add_special_tokens=True,
                 do_sample_frames=None):
        assert return_tensors == "pt" and isinstance(text, list) and len(text) == 1
        self.calls.append({"text": text[0], "videos": videos, "add_special_tokens": add_special_tokens,
                           "do_sample_frames": do_sample_frames})
        ids = [128000] if add_special_tokens else []        # a second BOS unless told not to
        clips = iter(videos or [])
        for k, part in enumerate(text[0].split("<|video|>")):
            if k:
                ids += [128003] * (len(next(clips)) * self.tokens_per_frame)
            for j, piece in enumerate(part.split(PLM_BOS)):
                if j:
                    ids.append(128000)
                ids += [100] * len(piece)
        batch = _FakeBatch(input_ids=np.array([ids]), attention_mask=np.ones((1, len(ids)), int))
        if videos:
            batch["pixel_values_videos"] = np.stack(videos)
        return batch


def _fake_plm_modules(reply, *, shipped=None, video_token_id=128003):
    modules, log = _fake_heavy_modules("5.22.2", reply)
    tf = modules["transformers"]
    model_class = tf.LlavaNextVideoForConditionalGeneration
    del tf.LlavaNextVideoForConditionalGeneration

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            proc = PerceptionLMProcessor(reply, shipped)
            log["processors"].append(proc)
            return proc

    class AutoConfig:
        @staticmethod
        def from_pretrained(model_id, revision=None):
            return types.SimpleNamespace(architectures=["PerceptionLMForConditionalGeneration"],
                                         video_token_id=video_token_id)
    tf.AutoProcessor, tf.AutoConfig = AutoProcessor, AutoConfig
    tf.PerceptionLMForConditionalGeneration = model_class
    return modules, log


@pytest.fixture
def plm_modules(monkeypatch):
    def install(reply="B", **kwargs):
        modules, log = _fake_plm_modules(reply, **kwargs)
        for name in ("torch", "transformers"):
            monkeypatch.setitem(sys.modules, name, modules[name])
        monkeypatch.setattr(al.HFVideoObserver, "load_frame",
                            staticmethod(lambda path, size: np.zeros((size[1], size[0], 3), np.uint8)))
        return log
    return install


def test_hf_video_observer_perception_lm(plm_modules):
    log = plm_modules(reply="B")
    obs = al.HFVideoObserver(PLM_MODEL, "main", max_new_tokens=8)
    assert obs.chat_format == "perception_lm" and obs.video_token_id == 128003
    assert obs.info["chat_format"] == "perception_lm" and obs.info["shipped_chat_template_renders_video"] is True
    assert obs.info["model_class"] == "PerceptionLMForConditionalGeneration"
    proc = log["processors"][0]
    assert proc.template_calls == [None, None]                 # load-time probes, the shipped template
    clips = [{"video_index": 1, "label": "Video of 4 frames in time order:", "paths": ["a", "b", "c", "d"]}]
    segments = ["intro\nVideo of 4 frames in time order:\n", "\nQuestion: q?\nA. x\nB. y\nAnswer with a single letter."]
    assert obs.observe("sys prompt", segments, clips, (4, 2)) == "B"
    call = proc.calls[-1]
    assert call["add_special_tokens"] is False and call["do_sample_frames"] is False
    assert call["text"] == al.render_plm_chat(
        [{"role": "system", "content": "sys prompt"},
         {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "".join(segments)}]}], PLM_BOS)
    assert call["text"].startswith(PLM_BOS) and call["text"].count(PLM_BOS) == 1
    assert "<|end_header_id|>\n\n<|video|>intro\n" in call["text"]
    info = obs.last_request_info
    assert info["video_tokens_per_video"] == [4 * 256] and info["video_tokens_per_frame"] == 256
    assert info["pixel_values_videos_shape"] == [1, 4, 2, 4, 3] and info["frames_per_video"] == [4]
    gen = log["generate"][-1]
    assert gen["pad_token_id"] == 128009 and gen["max_new_tokens"] == 8      # no pad token: eos
    # text-only request: no videos, no do_sample_frames
    obs.observe("sys", ["just text"], [], None)
    assert proc.calls[-1]["do_sample_frames"] is None and proc.calls[-1]["videos"] is None


def test_hf_video_observer_perception_lm_one_clip_per_request(plm_modules):
    log = plm_modules()
    obs = al.HFVideoObserver(PLM_MODEL, "main", max_new_tokens=8)
    clips = [{"video_index": k, "label": f"  Video {k}: P{k}", "paths": ["a", "b"]} for k in (1, 2)]
    with pytest.raises(al.EmitError, match="one clip per request"):
        obs.observe("sys", ["head\n  Video 1: P1\n", "\n  Video 2: P2\n", "tail"], clips, (4, 2))
    assert log["generate"] == []


def test_hf_video_observer_perception_lm_double_bos_is_caught(plm_modules, monkeypatch):
    plm_modules()
    obs = al.HFVideoObserver(PLM_MODEL, "main", max_new_tokens=8)
    real_call = PerceptionLMProcessor.__call__
    monkeypatch.setattr(PerceptionLMProcessor, "__call__",
                        lambda self, **kw: real_call(self, **dict(kw, add_special_tokens=True)))
    with pytest.raises(RuntimeError, match="exactly one BOS"):
        obs.observe("sys", ["just text"], [], None)


@pytest.mark.parametrize("change,message", [
    ({"shipped": lambda messages: al.render_plm_chat(messages, PLM_BOS).replace("<|video|>BEFORE", "BEFORE<|video|>")},
     "is not PLM_CHAT_TEMPLATE"),
    ({"shipped": lambda messages: al.render_plm_chat(messages, "")}, "is not PLM_CHAT_TEMPLATE"),
    ({"video_token_id": 128004}, "but 128004 in the config"),
])
def test_hf_video_observer_perception_lm_refuses_mismatches(plm_modules, change, message):
    plm_modules(**change)
    with pytest.raises(RuntimeError, match=message):
        al.HFVideoObserver(PLM_MODEL, "main")


def test_hf_video_observer_refuses_an_unknown_video_token(plm_modules, monkeypatch):
    plm_modules()
    monkeypatch.setattr(PerceptionLMProcessor, "video_token", "<|vid|>")
    with pytest.raises(RuntimeError, match="supported: '<video>'"):
        al.HFVideoObserver(PLM_MODEL, "main")


# --- emit.sbatch: MODEL_ID / INPUT_FORMAT / OUT_NAME ------------------------- #
def _emit_env(tmp_path, **extra):
    root = tmp_path / "multiaux"
    s1 = root / "stage1"
    for gene, role in (("g_a", "top"), ("g_b", "top"), ("g_c", "bottom"), ("g_d", "bottom")):
        (s1 / "captures" / gene).mkdir(parents=True)
        (s1 / "captures" / gene / "manifest.json").write_text("{}")
        (s1 / "captures" / gene / "states.npz").write_text("")
    (s1 / "parents.txt").write_text("g_a top /x\ng_b top /x\ng_c bottom /x\ng_d bottom /x\n")
    (s1 / "fitness_map.json").write_text("{}")
    hf = tmp_path / "hf"
    snap = hf / "hub" / f"models--{VIDEO_MODEL.replace('/', '--')}" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # uv stand-in: record the aux_library.py arguments, write nothing, fail.
    (bin_dir / "uv").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FAKE_UV_ARGS"\nexit 3\n')
    (bin_dir / "uv").chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if k not in ("MODEL_ID", "INPUT_FORMAT", "OUT_NAME", "HF_HOME", "HF_HUB_OFFLINE", "SLURM_JOB_ID",
                        "EMIT_EXISTING", "MODES", "SAMPLES")}
    env.update(PATH=f"{bin_dir}:{os.environ['PATH']}", MULTIAUX_ROOT=str(root), MULTIAUX_REPO=REPO,
               MULTIAUX_HF_HOME=str(hf), MULTIAUX_UV_CACHE_DIR=str(tmp_path / "uvcache"),
               FAKE_UV_ARGS=str(tmp_path / "uv_args.txt"), **extra)
    return root, env


def _run_emit(env):
    return subprocess.run(["bash", os.path.join(REPO, "scripts", "multiaux", "emit.sbatch")],
                          env=env, capture_output=True, text=True)


def test_emit_sbatch_video_run_gets_its_own_dir(tmp_path):
    root, env = _emit_env(tmp_path, MODEL_ID=VIDEO_MODEL, OUT_NAME="libraries_video")
    gemma = root / "stage1" / "libraries"
    gemma.mkdir()
    (gemma / "library_visual_s0.json").write_text("{}")     # Gemma's libraries do not block this run
    r = _run_emit(env)
    out = root / "stage1" / "libraries_video"
    assert r.returncode != 0 and f"wrote no library_*.json to {out}" in r.stderr, r.stderr
    args = (tmp_path / "uv_args.txt").read_text().splitlines()
    assert args[args.index("--model-id") + 1] == VIDEO_MODEL
    assert args[args.index("--out-dir") + 1] == str(out)
    assert args[args.index("--input-format") + 1] == "auto"
    settings = (out / "emit.env").read_text()
    assert "INPUT_FORMAT=auto" in settings and "OUT_NAME=libraries_video" in settings
    assert f"MODEL_ID={VIDEO_MODEL}" in settings
    assert sorted(os.listdir(gemma)) == ["library_visual_s0.json"]
    r = _run_emit(dict(env, INPUT_FORMAT="video"))
    assert "already has library_*.json" not in r.stderr
    args = (tmp_path / "uv_args.txt").read_text().splitlines()
    assert args[args.index("--input-format") + 1] == "video"


def test_emit_sbatch_defaults_and_refusals(tmp_path):
    root, env = _emit_env(tmp_path)
    r = _run_emit(dict(env, OUT_NAME="../elsewhere"))
    assert r.returncode != 0 and "OUT_NAME must be a plain directory name" in r.stderr
    r = _run_emit(dict(env, INPUT_FORMAT="frames"))
    assert r.returncode != 0 and "INPUT_FORMAT must be auto, images or video" in r.stderr
    assert not (tmp_path / "uv_args.txt").exists()
    # Default model (Gemma) is not in this cache: the preflight names it; nothing runs.
    r = _run_emit(env)
    assert r.returncode != 0 and "has no snapshot of google/gemma-3-27b-it" in r.stderr
    r = _run_emit(dict(env, MODEL_ID=VIDEO_MODEL))
    assert f"wrote no library_*.json to {root / 'stage1' / 'libraries'}" in r.stderr, r.stderr
    args = (tmp_path / "uv_args.txt").read_text().splitlines()
    assert args[args.index("--input-format") + 1] == "auto"
    assert args[args.index("--out-dir") + 1] == str(root / "stage1" / "libraries")
    r = _run_emit(dict(env, MODEL_ID=VIDEO_MODEL, OUT_NAME="captures"))
    assert r.returncode != 0 and "OUT_NAME=captures is the capture directory" in r.stderr


def test_emit_sbatch_never_mixes_models_in_one_dir(tmp_path):
    root, env = _emit_env(tmp_path, MODEL_ID=VIDEO_MODEL)
    gemma = root / "stage1" / "libraries"
    gemma.mkdir()
    (gemma / "library_visual_s0.json").write_text("{}")
    (gemma / "emit.env").write_text("# gemma run\nMODEL_ID=google/gemma-3-27b-it\nINPUT_FORMAT=auto\n")
    before = {p.name: p.read_text() for p in gemma.iterdir()}
    # Video model without OUT_NAME: refused, and the message points at OUT_NAME.
    r = _run_emit(env)
    assert r.returncode != 0 and "already has library_*.json" in r.stderr and "OUT_NAME" in r.stderr
    # EMIT_EXISTING=keep does not let a second model write into the Gemma dir.
    r = _run_emit(dict(env, EMIT_EXISTING="keep"))
    assert r.returncode != 0 and "holds libraries of MODEL_ID=google/gemma-3-27b-it" in r.stderr, r.stderr
    assert not (tmp_path / "uv_args.txt").exists()
    assert {p.name: p.read_text() for p in gemma.iterdir()} == before
    # The same model may keep going in its own dir.
    video = root / "stage1" / "libraries_video"
    video.mkdir()
    (video / "library_visual_s0.json").write_text("{}")
    (video / "emit.env").write_text(f"MODEL_ID={VIDEO_MODEL}\n")
    r = _run_emit(dict(env, OUT_NAME="libraries_video", EMIT_EXISTING="keep"))
    assert "holds libraries of" not in r.stderr and (tmp_path / "uv_args.txt").exists(), r.stderr
