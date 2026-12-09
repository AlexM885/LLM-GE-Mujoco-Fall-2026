"""Video-capable VLM observers for the LLM-GE aux-reward / critique pipeline.

``behavior_observer.HFObserver`` feeds a rollout to the VLM as a flat list of
separate images. This module adds ``VideoObserver``, a drop-in replacement with
the same ``observe(system_prompt, user_text, frame_files, mode)`` interface that
can instead hand the VLM the frames as ONE video clip, plus controls that make
experiments on "does temporal input matter?" possible:

    VLM_INPUT_MODE   video | images      (default: video for video families)
    VLM_FRAME_ORDER  original | reversed | shuffled   (default: original)
    VLM_VIDEO_FPS    playback fps written into the mp4 (default 10; 4 for Cosmos)
    VLM_OBSERVER_TEMPERATURE / _TOP_P / _SEED   same sampling hooks as HFObserver
    VLM_BLOCKLIST    comma list of model-id substrings that are refused
                     (default below); VLM_ALLOW_BLOCKED=1 disables the guard

Model families (chosen from the model id by ``detect_family``):

    images       Gemma 3 and anything else fed separate images (legacy HFObserver)
    llava_video  llava-hf/LLaVA-NeXT-Video-*   (in-memory frame array)
    chat_video   Gemma 4, Molmo 2, SmolVLM2    (chat template takes an mp4 path,
                 or a list of images when VLM_INPUT_MODE=images)
    cosmos_video nvidia/Cosmos-Reason*         (in-memory clip, fps 4, think/answer
                 format, >= 4096 new tokens; the <think> block is stripped)

IMPORTANT: the per-family loading code follows each model's documented
transformers usage but has NOT been run against real weights from the place it
was written. Run ``scripts/video_vlm/smoke_model.py`` once per model first.

Heavy imports (torch/transformers) are lazy so the pure helpers can be unit
tested on a laptop.
"""

from __future__ import annotations

import os
import random
import re
import sys
import tempfile
from typing import Any, Sequence

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

FAMILY_IMAGES = "images"
FAMILY_LLAVA_VIDEO = "llava_video"
FAMILY_CHAT_VIDEO = "chat_video"
FAMILY_COSMOS_VIDEO = "cosmos_video"

ORDERS = ("original", "reversed", "shuffled")
INPUT_MODES = ("video", "images")

#: Refused unless VLM_ALLOW_BLOCKED=1. Encodes the project rule "no Chinese
#: models". Qwen itself and Molmo2-4B/8B (built on Qwen3) stay blocked.
#: Cosmos-Reason is allowed: it is owned and developed by NVIDIA (research
#: advisor's decision), even though it was post-trained from a Qwen-VL base.
#: Edit via VLM_BLOCKLIST if the rule changes.
DEFAULT_BLOCKLIST = ("qwen", "molmo2-4b", "molmo2-8b",
                     "deepseek", "internvl", "minicpm", "glm", "yi-vl")

#: Cosmos-Reason is a reasoning model; NVIDIA's card asks for this format and
#: >= 4096 new tokens. We strip the <think> block and keep the <answer>.
REASONING_SUFFIX = (
    "Answer the question in the following format: <think>\nyour reasoning\n"
    "</think>\n\n<answer>\nyour answer\n</answer>."
)

#: per-model chat-template settings for FAMILY_CHAT_VIDEO (matched by substring)
CHAT_MODELS = {
    "gemma-4": {"video_key": "video", "image_key": "image", "loader": "multimodal",
                "trust_remote_code": False},
    "molmo2": {"video_key": "video", "image_key": "image", "loader": "imagetext",
               "trust_remote_code": True},
    # SmolVLM2's own examples put images before the question; with text first the
    # 2.2B model answered with an immediate end-of-utterance in images mode.
    "smolvlm2": {"video_key": "path", "image_key": "path", "loader": "imagetext",
                 "trust_remote_code": False, "media_first": True},
}


# --------------------------------------------------------------------------- #
# Pure helpers (unit tested)
# --------------------------------------------------------------------------- #
def blocklist() -> tuple:
    raw = os.environ.get("VLM_BLOCKLIST")
    if raw is None:
        return DEFAULT_BLOCKLIST
    return tuple(x.strip().lower() for x in raw.split(",") if x.strip())


def check_allowed(model_id: str) -> None:
    if os.environ.get("VLM_ALLOW_BLOCKED") == "1":
        return
    m = (model_id or "").lower()
    for bad in blocklist():
        if bad in m:
            raise ValueError(
                f"model {model_id!r} matches blocklist entry {bad!r} (project rule: no "
                f"Chinese models). Set VLM_BLOCKLIST to change the list, or "
                f"VLM_ALLOW_BLOCKED=1 to override.")


def detect_family(model_id: str) -> str:
    m = (model_id or "").lower()
    if "llava-next-video" in m or "llava_next_video" in m:
        return FAMILY_LLAVA_VIDEO
    if "cosmos-reason" in m:
        return FAMILY_COSMOS_VIDEO
    if chat_settings(model_id) is not None:
        return FAMILY_CHAT_VIDEO
    return FAMILY_IMAGES


def is_reasoning_model(model_id: str) -> bool:
    return "cosmos-reason" in (model_id or "").lower()


def chat_settings(model_id: str) -> dict | None:
    m = (model_id or "").lower().replace("gemma4", "gemma-4")
    for key, cfg in CHAT_MODELS.items():
        if key in m:
            return cfg
    return None


def reorder_frames(frames: Sequence[Any], order: str = "original",
                   seed: int = 0) -> list:
    """Return the frames in the requested temporal order.

    ``shuffled`` is deterministic for a given seed and never the identity
    permutation (when there are >= 2 frames), so the control is always a real
    scramble.
    """
    frames = list(frames)
    if order == "original" or len(frames) < 2:
        return frames
    if order == "reversed":
        return frames[::-1]
    if order == "shuffled":
        idx = list(range(len(frames)))
        random.Random(seed).shuffle(idx)
        if idx == sorted(idx):
            idx = idx[1:] + idx[:1]
        return [frames[i] for i in idx]
    raise ValueError(f"unknown frame order {order!r}; expected one of {ORDERS}")


def even_subsample(items: Sequence[Any], n: int) -> list:
    items = list(items)
    if n <= 0 or len(items) <= n:
        return items
    step = len(items) / float(n)
    return [items[int(i * step)] for i in range(n)]


def strip_reasoning(text: str) -> str:
    """Drop <think>...</think>; prefer an <answer>...</answer> body if present."""
    if not text:
        return text
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.S)
    if m:
        return m.group(1).strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:  # truncated mid-thought: nothing usable after it
        return text.split("<think>", 1)[0].strip()
    return text.strip()


def build_chat_content(cfg: dict, input_mode: str, text: str,
                       frames: Sequence[str], mp4_path: str | None = None,
                       image_loader=None) -> list:
    """Chat-template ``content`` list for FAMILY_CHAT_VIDEO models.

    video mode -> one {"type": "video", <video_key>: mp4_path}
    images mode -> one {"type": "image", <image_key>: image} per frame, where
    the image is a PIL image when image_key == "image" and the file path
    otherwise.
    """
    content: list = [{"type": "text", "text": text}]
    if not frames:
        return content
    if input_mode == "video":
        if not mp4_path:
            raise ValueError("video mode needs an mp4 path")
        content.append({"type": "video", cfg["video_key"]: mp4_path})
        return content
    key = cfg["image_key"]
    images = []
    for f in frames:
        val = image_loader(f) if (key == "image" and image_loader) else f
        images.append({"type": "image", key: val})
    if cfg.get("media_first"):
        return images + content
    return content + images


def _sampling_from_env() -> dict:
    temp = float(os.environ.get("VLM_OBSERVER_TEMPERATURE", "0") or 0)
    top_p = float(os.environ.get("VLM_OBSERVER_TOP_P", "1.0") or 1.0)
    seed = os.environ.get("VLM_OBSERVER_SEED")
    return {"temperature": temp, "top_p": top_p,
            "seed": int(seed) if seed not in (None, "") else None}


# --------------------------------------------------------------------------- #
# Observer
# --------------------------------------------------------------------------- #
class VideoObserver:
    """HFObserver-compatible observer with video input and frame-order controls."""

    def __init__(self, model_id: str, revision: str = "main",
                 dtype: str = "bfloat16", max_new_tokens: int = 512,
                 family: str | None = None, input_mode: str | None = None,
                 frame_order: str | None = None, fps: float | None = None,
                 order_seed: int = 0, image_observer: Any = None):
        check_allowed(model_id)
        self.model_id = model_id
        self.revision = revision
        self.dtype = dtype
        self.family = family or detect_family(model_id)
        self.input_mode = (input_mode or os.environ.get("VLM_INPUT_MODE")
                           or ("images" if self.family == FAMILY_IMAGES else "video"))
        self.frame_order = frame_order or os.environ.get("VLM_FRAME_ORDER", "original")
        default_fps = 4 if self.family == FAMILY_COSMOS_VIDEO else 10
        self.fps = float(fps or os.environ.get("VLM_VIDEO_FPS", default_fps))
        self.order_seed = order_seed
        self.reasoning = is_reasoning_model(model_id)
        self.max_new_tokens = max(max_new_tokens, 4096) if self.reasoning else max_new_tokens
        self.chat_cfg = chat_settings(model_id)
        if self.input_mode not in INPUT_MODES:
            raise ValueError(f"VLM_INPUT_MODE must be one of {INPUT_MODES}")
        if self.frame_order not in ORDERS:
            raise ValueError(f"VLM_FRAME_ORDER must be one of {ORDERS}")
        if self.family == FAMILY_CHAT_VIDEO and not self.chat_cfg:
            raise ValueError(f"no chat settings for {model_id!r}; add it to CHAT_MODELS")

        self._image_observer = image_observer
        self.model = self.processor = self.torch = None
        if self._image_observer is not None:
            return
        if self.family == FAMILY_IMAGES or (
                self.family == FAMILY_COSMOS_VIDEO and self.input_mode == "images"):
            self._image_observer = _hf_observer_cls()(
                model_id, revision, dtype=dtype, max_new_tokens=self.max_new_tokens)
            return
        self._load_model()

    # ----- provenance recorded into the aux-reward cache ------------------- #
    @property
    def config(self) -> dict:
        return {"model_id": self.model_id, "family": self.family,
                "input_mode": self.input_mode, "frame_order": self.frame_order,
                "fps": self.fps, "reasoning": self.reasoning,
                "max_new_tokens": self.max_new_tokens, **{
                    f"sampling_{k}": v for k, v in _sampling_from_env().items()}}

    # ----- public API ------------------------------------------------------ #
    def observe(self, system_prompt: str, user_text: str,
                frame_files: Sequence[str], mode: str) -> str:
        frames = list(frame_files) if mode == "visual" else []
        frames = reorder_frames(frames, self.frame_order, self.order_seed)
        if self.reasoning:
            system_prompt = f"{system_prompt}\n\n{REASONING_SUFFIX}"
        if self._image_observer is not None:
            out = self._image_observer.observe(system_prompt, user_text, frames, mode)
        elif self.family == FAMILY_LLAVA_VIDEO:
            out = self._generate_llava(system_prompt, user_text, frames)
        elif self.family == FAMILY_COSMOS_VIDEO:
            out = self._generate_cosmos(system_prompt, user_text, frames)
        else:
            out = self._generate_chat(system_prompt, user_text, frames)
        if out and (self.reasoning or "<think>" in out or "</think>" in out):
            raw_out = out
            out = strip_reasoning(out)
            if not out:   # all thinking, no answer: usually the token budget ran out mid-thought
                print(f"[VideoObserver][debug] empty after strip_reasoning; raw_len={len(raw_out)} "
                      f"tail={raw_out[-160:]!r}", flush=True)
        return out

    # ----- model loading --------------------------------------------------- #
    def _load_model(self) -> None:
        import torch
        self.torch = torch
        dt = {"bfloat16": torch.bfloat16, "float16": torch.float16,
              "float32": torch.float32}.get(self.dtype, torch.bfloat16)
        if self.family == FAMILY_LLAVA_VIDEO:
            from transformers import (LlavaNextVideoForConditionalGeneration,
                                      LlavaNextVideoProcessor)
            self.processor = LlavaNextVideoProcessor.from_pretrained(
                self.model_id, revision=self.revision)
            self.model = LlavaNextVideoForConditionalGeneration.from_pretrained(
                self.model_id, revision=self.revision, torch_dtype=dt,
                device_map="auto")
        elif self.family == FAMILY_COSMOS_VIDEO:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, revision=self.revision)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, revision=self.revision, torch_dtype=dt,
                device_map="auto")
        else:
            from transformers import AutoProcessor
            if self.chat_cfg["loader"] == "multimodal":
                try:
                    from transformers import AutoModelForMultimodalLM as AutoCls
                except ImportError:  # older transformers
                    from transformers import AutoModelForImageTextToText as AutoCls
            else:
                from transformers import AutoModelForImageTextToText as AutoCls
            trust = self.chat_cfg["trust_remote_code"]
            # Molmo2's bundled remote code breaks on transformers 5 (processor kwargs), and
            # transformers 5 ships its own Molmo2, so default to the native one.
            # VLM_TRUST_REMOTE_CODE=1 forces the bundled code (use with transformers 4.x).
            if os.environ.get("VLM_TRUST_REMOTE_CODE") is not None:
                trust = os.environ["VLM_TRUST_REMOTE_CODE"] == "1"
            elif self.family == FAMILY_CHAT_VIDEO and "molmo2" in self.model_id.lower():
                trust = False
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, revision=self.revision, trust_remote_code=trust)
            self.model = AutoCls.from_pretrained(
                self.model_id, revision=self.revision, dtype=dt,
                device_map="auto", trust_remote_code=trust)
        self.model.eval()

    # ----- generation ------------------------------------------------------ #
    def _gen_kwargs(self) -> dict:
        s = _sampling_from_env()
        kw: dict = {"max_new_tokens": self.max_new_tokens}
        if s["temperature"] > 0:
            kw.update(do_sample=True, temperature=s["temperature"], top_p=s["top_p"])
            if s["seed"] is not None:
                self.torch.manual_seed(s["seed"])
                if self.torch.cuda.is_available():
                    self.torch.cuda.manual_seed_all(s["seed"])
        else:
            kw["do_sample"] = False
        return kw

    @staticmethod
    def _load_clip(frame_files: Sequence[str]):
        import numpy as np
        from PIL import Image
        return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in frame_files])

    @staticmethod
    def _open_image(path: str):
        from PIL import Image
        return Image.open(path).convert("RGB")

    def _write_mp4(self, frame_files: Sequence[str], path: str) -> str:
        import imageio.v2 as imageio
        imageio.mimsave(path, list(self._load_clip(frame_files)),
                        fps=self.fps, macro_block_size=1)
        return path

    def _to_device(self, inputs):
        dev, dt = self.model.device, self.model.dtype
        return {k: (v.to(dev, dtype=dt) if getattr(v, "is_floating_point", lambda: False)()
                    else v.to(dev)) for k, v in inputs.items()}

    def _log_input_shapes(self, inputs) -> None:
        """Print once what the model actually receives (frame count shows here)."""
        if getattr(self, "_shapes_logged", False):
            return
        self._shapes_logged = True
        shapes = {k: tuple(getattr(v, "shape", ())) for k, v in dict(inputs).items()}
        print(f"[VideoObserver] model inputs: {shapes}", flush=True)

    def _decode(self, inputs, out) -> str:
        prompt_len = inputs["input_ids"].shape[1]
        new_ids = out[0][prompt_len:]
        text = self.processor.decode(new_ids, skip_special_tokens=True)
        if not text.strip() or os.environ.get("VLM_DEBUG") == "1":
            raw = self.processor.decode(new_ids, skip_special_tokens=False)
            print(f"[VideoObserver][debug] prompt_len={prompt_len} new_tokens={len(new_ids)} "
                  f"first_ids={[int(i) for i in new_ids[:8]]} raw={raw[:200]!r}", flush=True)
            if os.environ.get("VLM_DEBUG") == "1":
                tail = self.processor.decode(inputs["input_ids"][0][-60:], skip_special_tokens=False)
                print(f"[VideoObserver][debug] prompt tail={tail!r}", flush=True)
        return text

    def _generate_chat(self, system_prompt: str, user_text: str,
                       frames: Sequence[str]) -> str:
        """Gemma 4 / Molmo 2 / SmolVLM2: the chat template loads the video itself."""
        text = f"{system_prompt}\n\n{user_text}"
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = None
            if frames and self.input_mode == "video":
                mp4 = self._write_mp4(frames, os.path.join(tmp, "clip.mp4"))
            content = build_chat_content(self.chat_cfg, self.input_mode, text, frames,
                                         mp4, image_loader=self._open_image)
            extra: dict = {}
            if self.input_mode == "video" and os.environ.get("VLM_SAMPLE_FRAMES") != "1":
                # The clip already holds exactly the frames we chose; stop the model's
                # processor from resampling it (it may keep only a few frames, or ask
                # for more frames than the clip has).
                extra["processor_kwargs"] = {"do_sample_frames": False}
            inputs = self.processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt",
                padding=True, **extra)
            self._log_input_shapes(inputs)
            inputs = self._to_device(inputs)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **self._gen_kwargs())
        return self._decode(inputs, out)

    def _generate_cosmos(self, system_prompt: str, user_text: str,
                         frames: Sequence[str]) -> str:
        """Cosmos-Reason1 (Qwen2.5-VL architecture): in-memory clip, fps declared."""
        msgs = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": user_text}]
                 + ([{"type": "video"}] if frames else [])}]
        text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        kwargs: dict = {"text": [text], "padding": True, "return_tensors": "pt"}
        if frames:
            kwargs["videos"] = [self._load_clip(frames)]
        try:
            inputs = self.processor(**({**kwargs, "fps": self.fps} if frames else kwargs))
        except (TypeError, ValueError) as exc:
            print(f"[VideoObserver] processor rejected fps kwarg ({exc}); retrying without",
                  flush=True)
            inputs = self.processor(**kwargs)
        inputs = self._to_device(inputs)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **self._gen_kwargs())
        return self._decode(inputs, out)

    def _generate_llava(self, system_prompt: str, user_text: str,
                        frames: Sequence[str]) -> str:
        """LLaVA-NeXT-Video: documented raw-prompt route with an in-memory clip."""
        content = [{"type": "text", "text": f"{system_prompt}\n\n{user_text}"}]
        kwargs: dict = {}
        if frames:
            content.append({"type": "video"})
            kwargs["videos"] = self._load_clip(frames)
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True)
        inputs = self.processor(text=prompt, return_tensors="pt", **kwargs)
        inputs = self._to_device(inputs)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **self._gen_kwargs())
        return self._decode(inputs, out)


# --------------------------------------------------------------------------- #
# Factory used by vlm_aux_reward.emit_aux_reward
# --------------------------------------------------------------------------- #
def _hf_observer_cls():
    try:
        from src.behavior_observer import HFObserver
    except ImportError:  # pragma: no cover - path fallback
        from behavior_observer import HFObserver
    return HFObserver


def make_observer(model_id: str, revision: str = "main", dtype: str = "bfloat16",
                  max_new_tokens: int = 512):
    """Legacy HFObserver unless video input or a frame-order control is requested."""
    check_allowed(model_id)
    family = detect_family(model_id)
    mode = os.environ.get("VLM_INPUT_MODE") or (
        "images" if family == FAMILY_IMAGES else "video")
    order = os.environ.get("VLM_FRAME_ORDER", "original")
    if family == FAMILY_IMAGES and mode == "images" and order == "original":
        return _hf_observer_cls()(model_id, revision, dtype=dtype,
                                  max_new_tokens=max_new_tokens)
    return VideoObserver(model_id, revision, dtype=dtype, max_new_tokens=max_new_tokens)


def observer_config(observer: Any) -> dict:
    """Provenance dict for the cache record (works for both observer classes)."""
    cfg = getattr(observer, "config", None)
    if isinstance(cfg, dict):
        return cfg
    return {"family": FAMILY_IMAGES, "input_mode": "images",
            "frame_order": "original", **{
                f"sampling_{k}": v for k, v in _sampling_from_env().items()}}
