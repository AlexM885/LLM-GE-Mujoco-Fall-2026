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
