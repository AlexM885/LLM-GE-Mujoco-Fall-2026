"""Tests for scripts/video_vlm/probe.py pure helpers and capture loading."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "video_vlm"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import probe  # noqa: E402


def test_parsers():
    assert probe.parse_arrow("Normal") == "normal"
    assert probe.parse_arrow("It was played in reverse.") == "reversed"
    assert probe.parse_arrow("reversed") == "reversed"
    assert probe.parse_arrow("normal or reversed?") is None        # ambiguous
    assert probe.parse_arrow("") is None
    assert probe.parse_direction("Right.") == "right"
    assert probe.parse_direction("toward the left") == "left"
    assert probe.parse_direction("left or right") is None
    assert probe.parse_direction("copyright") is None              # word boundary


def test_truth():
    assert probe.truth("arrow", "original", "right") == "normal"
    assert probe.truth("arrow", "reversed", "right") == "reversed"
    assert probe.truth("direction", "original", "right") == "right"
    assert probe.truth("direction", "reversed", "right") == "left"
    assert probe.truth("direction", "reversed", "left") == "right"


def _make_capture(tmp_path, dists):
    d = tmp_path / "policy_0"
    (d / "frames").mkdir(parents=True)
    tel = {"episodes": [], "frames": []}
    idx = 0
    for ep, dist in enumerate(dists):
        tel["episodes"].append({"index": ep, "distance": dist})
        for step in range(4):
            name = f"frames/frame_{idx:04d}.png"
            (d / name).write_bytes(b"x")
            tel["frames"].append({"index": idx, "episode": ep, "step": step, "file": name})
            idx += 1
    (d / "telemetry.json").write_text(json.dumps(tel))
    return str(d)


def test_load_clips_groups_by_episode_and_drops_non_forward(tmp_path):
    cap = _make_capture(tmp_path, [10.0, 0.1, 12.0])
    clips = probe.load_clips(cap)
    assert [c[0] for c in clips] == ["policy_0_ep0", "policy_0_ep2"]
    assert len(clips[0][1]) == 4
    # frames stay in temporal (index) order
    assert clips[0][1] == sorted(clips[0][1])


def test_score_rows():
    rows = []
    for task, variant, ok in [("arrow", "original", 1), ("arrow", "reversed", 1),
                              ("direction", "original", 1), ("direction", "reversed", 0)]:
        rows.append({"clip": "c0", "policy": "p0", "task": task, "variant": variant, "correct": ok})
    (s,) = probe.score_rows(rows)
    assert s["score"] == 0.75 and s["arrow_acc"] == 1.0 and s["direction_acc"] == 0.5
