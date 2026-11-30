"""Unit tests for src/video_observer.py (no GPU, no torch needed)."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
full = os.path.join(ROOT, "src")
if full not in sys.path:
    sys.path.insert(0, full)

import video_observer as vo  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("VLM_INPUT_MODE", "VLM_FRAME_ORDER", "VLM_BLOCKLIST", "VLM_ALLOW_BLOCKED"):
        monkeypatch.delenv(k, raising=False)


def test_detect_family():
    assert vo.detect_family("llava-hf/LLaVA-NeXT-Video-7B-hf") == vo.FAMILY_LLAVA_VIDEO
    assert vo.detect_family("allenai/Molmo2-O-7B") == vo.FAMILY_CHAT_VIDEO
    assert vo.detect_family("google/gemma-4-E4B-it") == vo.FAMILY_CHAT_VIDEO
    assert vo.detect_family("google/gemma-4-31B-it") == vo.FAMILY_CHAT_VIDEO
    assert vo.detect_family("HuggingFaceTB/SmolVLM2-2.2B-Instruct") == vo.FAMILY_CHAT_VIDEO
    assert vo.detect_family("nvidia/Cosmos-Reason1-7B") == vo.FAMILY_COSMOS_VIDEO
    assert vo.detect_family("google/gemma-3-12b-it") == vo.FAMILY_IMAGES
    assert vo.detect_family("meta-llama/Llama-3.2-11B-Vision-Instruct") == vo.FAMILY_IMAGES


def test_blocklist_default():
    for bad in ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen3-VL-8B-Instruct",
                "allenai/Molmo2-8B", "allenai/Molmo2-4B", "OpenGVLab/InternVL3-8B"):
        with pytest.raises(ValueError):
            vo.check_allowed(bad)
    for ok in ("google/gemma-3-12b-it", "google/gemma-4-E4B-it", "allenai/Molmo2-O-7B",
               "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "llava-hf/LLaVA-NeXT-Video-7B-hf",
               "nvidia/Cosmos-Reason1-7B"):
        vo.check_allowed(ok)


def test_blocklist_env_overrides(monkeypatch):
    monkeypatch.setenv("VLM_BLOCKLIST", "gemma-3")
    with pytest.raises(ValueError):
        vo.check_allowed("google/gemma-3-12b-it")
    vo.check_allowed("Qwen/Qwen2.5-VL-7B-Instruct")      # no longer listed
    monkeypatch.setenv("VLM_ALLOW_BLOCKED", "1")
    vo.check_allowed("google/gemma-3-12b-it")


def test_observer_and_factory_refuse_blocked_models():
    with pytest.raises(ValueError):
        vo.VideoObserver("Qwen/Qwen2.5-VL-7B-Instruct", image_observer=FakeImageObserver())
    with pytest.raises(ValueError):
        vo.make_observer("Qwen/Qwen2.5-VL-7B-Instruct")


def test_reorder_frames():
    f = list(range(8))
    assert vo.reorder_frames(f, "original") == f
    assert vo.reorder_frames(f, "reversed") == f[::-1]
    a = vo.reorder_frames(f, "shuffled", seed=3)
    assert a == vo.reorder_frames(f, "shuffled", seed=3)       # deterministic
    assert sorted(a) == f and a != f                            # permutation, not identity
    assert vo.reorder_frames([1], "shuffled") == [1]
    with pytest.raises(ValueError):
        vo.reorder_frames(f, "sideways")


def test_shuffle_never_identity_across_seeds():
    f = list(range(3))
    for seed in range(200):
        assert vo.reorder_frames(f, "shuffled", seed=seed) != f


def test_even_subsample():
    assert vo.even_subsample(list(range(16)), 8) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert vo.even_subsample([1, 2, 3], 8) == [1, 2, 3]


def test_strip_reasoning():
    assert vo.strip_reasoning("<think>blah</think>\n\n<answer>\n{\"a\": 1}\n</answer>") == '{"a": 1}'
    assert vo.strip_reasoning("<think>blah</think> right") == "right"
    assert vo.strip_reasoning("<think>never closed ...") == ""
    assert vo.strip_reasoning("plain") == "plain"


def test_build_chat_content_video_and_images():
    gemma = vo.chat_settings("google/gemma-4-E4B-it")
    smol = vo.chat_settings("HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    v = vo.build_chat_content(gemma, "video", "hi", ["a", "b"], "/tmp/c.mp4")
    assert v == [{"type": "text", "text": "hi"}, {"type": "video", "video": "/tmp/c.mp4"}]
    v = vo.build_chat_content(smol, "video", "hi", ["a"], "/tmp/c.mp4")
    assert v[1] == {"type": "video", "path": "/tmp/c.mp4"}
    imgs = vo.build_chat_content(gemma, "images", "hi", ["a", "b"], image_loader=lambda p: f"PIL({p})")
    assert imgs[1:] == [{"type": "image", "image": "PIL(a)"}, {"type": "image", "image": "PIL(b)"}]
    imgs = vo.build_chat_content(smol, "images", "hi", ["a"], image_loader=lambda p: f"PIL({p})")
    assert imgs == [{"type": "image", "path": "a"}, {"type": "text", "text": "hi"}]  # media first
    assert vo.build_chat_content(gemma, "video", "hi", []) == [{"type": "text", "text": "hi"}]
    with pytest.raises(ValueError):
        vo.build_chat_content(gemma, "video", "hi", ["a"], None)


class FakeImageObserver:
    def __init__(self):
        self.calls = []

    def observe(self, system_prompt, user_text, frame_files, mode):
        self.calls.append((system_prompt, user_text, list(frame_files), mode))
        return "<think>x</think><answer>ok</answer>"


def test_images_family_delegates_and_applies_order():
    fake = FakeImageObserver()
    obs = vo.VideoObserver("google/gemma-3-12b-it", image_observer=fake,
                           input_mode="images", frame_order="reversed")
    out = obs.observe("sys", "usr", ["a", "b", "c"], "visual")
    assert fake.calls[0][2] == ["c", "b", "a"]
    assert out == "ok"                                # think/answer tags stripped


def test_text_mode_sends_no_frames():
    fake = FakeImageObserver()
    obs = vo.VideoObserver("google/gemma-3-12b-it", image_observer=fake, input_mode="images")
    obs.observe("sys", "usr", ["a", "b"], "text")
    assert fake.calls[0][2] == []


def test_chat_family_images_mode_does_not_use_legacy_observer(monkeypatch):
    loaded = []
    monkeypatch.setattr(vo.VideoObserver, "_load_model", lambda self: loaded.append(self.model_id))
    monkeypatch.setattr(vo, "_hf_observer_cls", lambda: (_ for _ in ()).throw(AssertionError("legacy used")))
    obs = vo.VideoObserver("google/gemma-4-E4B-it", input_mode="images")
    assert loaded == ["google/gemma-4-E4B-it"] and obs.family == vo.FAMILY_CHAT_VIDEO
    assert obs.config["input_mode"] == "images"


def test_make_observer_legacy_path_for_gemma3(monkeypatch):
    made = {}

    class FakeHF:
        def __init__(self, model_id, revision, dtype="bfloat16", max_new_tokens=512):
            made["args"] = (model_id, revision, dtype, max_new_tokens)

    monkeypatch.setattr(vo, "_hf_observer_cls", lambda: FakeHF)
    obs = vo.make_observer("google/gemma-3-12b-it", "main", max_new_tokens=99)
    assert isinstance(obs, FakeHF) and made["args"][3] == 99


def test_make_observer_uses_video_observer_for_controls(monkeypatch):
    class FakeHF:
        def __init__(self, *a, **k):
            pass

        def observe(self, *a, **k):
            return ""

    monkeypatch.setattr(vo, "_hf_observer_cls", lambda: FakeHF)
    monkeypatch.setenv("VLM_FRAME_ORDER", "shuffled")
    obs = vo.make_observer("google/gemma-3-12b-it")
    assert isinstance(obs, vo.VideoObserver)
    cfg = vo.observer_config(obs)
    assert cfg["frame_order"] == "shuffled" and cfg["input_mode"] == "images"


def test_make_observer_gemma4_video_by_default(monkeypatch):
    monkeypatch.setattr(vo.VideoObserver, "_load_model", lambda self: None)
    obs = vo.make_observer("google/gemma-4-E4B-it")
    assert isinstance(obs, vo.VideoObserver) and obs.input_mode == "video"


def test_bad_env_values_rejected(monkeypatch):
    monkeypatch.setenv("VLM_FRAME_ORDER", "sideways")
    with pytest.raises(ValueError):
        vo.VideoObserver("google/gemma-3-12b-it", image_observer=FakeImageObserver())


def test_cosmos_is_reasoning_with_defaults(monkeypatch):
    monkeypatch.setattr(vo.VideoObserver, "_load_model", lambda self: None)
    obs = vo.VideoObserver("nvidia/Cosmos-Reason1-7B", max_new_tokens=512)
    assert obs.family == vo.FAMILY_COSMOS_VIDEO and obs.reasoning
    assert obs.max_new_tokens >= 4096 and obs.fps == 4.0 and obs.input_mode == "video"
    assert obs.config["reasoning"] is True


def test_cosmos_images_mode_delegates_with_reasoning_format():
    fake = FakeImageObserver()
    obs = vo.VideoObserver("nvidia/Cosmos-Reason1-7B", image_observer=fake,
                           input_mode="images", frame_order="reversed")
    out = obs.observe("sys", "usr", ["a", "b"], "visual")
    assert vo.REASONING_SUFFIX in fake.calls[0][0]       # format instruction added
    assert fake.calls[0][2] == ["b", "a"]
    assert out == "ok"


def test_make_observer_cosmos_uses_video_observer(monkeypatch):
    monkeypatch.setattr(vo.VideoObserver, "_load_model", lambda self: None)
    obs = vo.make_observer("nvidia/Cosmos-Reason1-7B", max_new_tokens=100)
    assert isinstance(obs, vo.VideoObserver) and obs.max_new_tokens >= 4096


def test_generate_cosmos_wiring_with_fakes(monkeypatch, tmp_path):
    import contextlib
    import types

    class FakeTensor:
        shape = (1, 3)

        def is_floating_point(self):
            return False

        def to(self, *a, **k):
            return self

    seen = {}

    class FakeProc:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            seen["msgs"] = msgs
            return "TEXT"

        def __call__(self, **kw):
            seen["kw"] = kw
            if "fps" in kw:
                raise TypeError("no fps")           # exercise the retry path
            return {"input_ids": FakeTensor()}

        def decode(self, ids, skip_special_tokens=True):
            return "<think>hmm</think><answer>RESULT</answer>"

    class FakeModel:
        device, dtype = "cpu", None

        def generate(self, **kw):
            return [[0, 0, 0, 9, 9]]

    monkeypatch.setattr(vo.VideoObserver, "_load_model", lambda self: None)
    monkeypatch.setattr(vo.VideoObserver, "_load_clip", staticmethod(lambda f: "CLIP"))
    obs = vo.VideoObserver("nvidia/Cosmos-Reason1-7B")
    obs.processor, obs.model = FakeProc(), FakeModel()
    obs.torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    out = obs.observe("SYS", "USR", ["a", "b"], "visual")
    assert out == "RESULT"
    assert seen["kw"]["videos"] == ["CLIP"] and "fps" not in seen["kw"]
    assert seen["msgs"][1]["content"][-1] == {"type": "video"}
    assert vo.REASONING_SUFFIX in seen["msgs"][0]["content"][0]["text"]
    # text-only call (no frames) adds no video entry
    obs.observe("SYS", "USR", [], "text")
    assert {"type": "video"} not in seen["msgs"][1]["content"]
