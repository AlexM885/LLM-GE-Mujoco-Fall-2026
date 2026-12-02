"""The open-weight VLM of the evidence repair (docs/VLM_REPAIR_TIER.md).

src/llm_mutation.py: evidence_repair() builds the prompt; this module turns a request (the
prompt plus the parent's evidence from src/mutation_evidence.py) into the model's answer:
draw_curves() draws the learning-curve plot, images_for() lists the images in the order the
prompt describes them (plot, then the frames of each clip), and OpenRouterModel calls the
open-weight model hosted on OpenRouter (default google/gemma-3-27b-it on one pinned provider).
scripts/vlm_spool_server.py uses the same pieces to serve the model from a GPU job instead.
"""
import json
import os
import re
import time

SYSTEM_PROMPT = ("You are the code-writing model of an evolutionary search over reinforcement-learning "
                 "configurations. Follow the instructions in the user's message exactly and return only "
                 "what it asks for.")
DEFAULT_MODEL = "google/gemma-3-27b-it"


def log(*parts):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *parts, flush=True)


# ---------------------------------------------------------------------------
# The learning-curve plot, drawn with PIL (no matplotlib on the cluster env).
# Same content as the plot the evidence block describes: one thin line per
# seed, their mean in black, the default configuration as dashed grey lines.
# ---------------------------------------------------------------------------
SEED_COLOURS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
                (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]


def draw_curves(evidence, path, width=792, height=484):
    from PIL import Image, ImageDraw, ImageFont
    curves = {int(seed): points for seed, points in evidence["curves"].items()}
    steps = sorted({int(step) for points in curves.values() for step, _ in points})
    reference_curves = {int(s): p for s, p in (evidence.get("reference_curves") or {}).items()}
    reference = sorted((int(s), v) for s, v in (evidence.get("reference") or {}).items() if int(s) <= max(steps))
    top = max([6500.0] + [ret for points in curves.values() for _, ret in points]) * 1.05
    bottom, xmax = -200.0, float(max(steps))
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=13)
        small = ImageFont.load_default(size=11)
    except TypeError:  # old Pillow
        font = small = ImageFont.load_default()
    left, right, upper, lower = 70, width - 20, 40, height - 50

    def xy(step, ret):
        return (left + (right - left) * step / xmax, lower - (lower - upper) * (ret - bottom) / (top - bottom))

    for k in range(6):  # grid and y labels
        value = bottom + (top - bottom) * k / 5
        y = xy(0, value)[1]
        d.line([(left, y), (right, y)], fill=(225, 225, 225))
        d.text((8, y - 7), f"{value:,.0f}", fill="black", font=small)
    for k in range(5):  # x labels
        step = xmax * k / 4
        x = xy(step, 0)[0]
        d.line([(x, upper), (x, lower)], fill=(235, 235, 235))
        d.text((x - 20, lower + 6), f"{step / 1000:.0f}k", fill="black", font=small)
    d.rectangle([left, upper, right, lower], outline="black")

    def dashed(points, colour, w):
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            n = max(1, int(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 // 8))
            for i in range(0, n, 2):
                a, b = i / n, min(1.0, (i + 1) / n)
                d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
                       fill=colour, width=w)

    for points in reference_curves.values():
        dashed([xy(s, r) for s, r in points], (170, 170, 170), 1)
    if reference:
        dashed([xy(0, 0)] + [xy(s, v) for s, v in reference], (120, 120, 120), 3)
    for k, (seed, points) in enumerate(sorted(curves.items())):
        d.line([xy(s, r) for s, r in points], fill=SEED_COLOURS[k % len(SEED_COLOURS)], width=1)
    mean = [sum(r for points in curves.values() for s2, r in points if s2 == s) /
            max(1, sum(1 for points in curves.values() for s2, _ in points if s2 == s)) for s in steps]
    d.line([xy(s, m) for s, m in zip(steps, mean)], fill="black", width=3)
    d.text((left, 10), f"Evaluation return during training ({len(curves)} seeds)", fill="black", font=font)
    d.text((left + 300, lower + 26), "environment steps of training", fill="black", font=small)
    legend = [((0, 0, 0), "mean of the seeds (thick black)"), (SEED_COLOURS[0], "one seed (thin, coloured)"),
              ((120, 120, 120), "default XQC configuration, mean of 40 seeds (thick dashed grey)")]
    if reference_curves:
        legend.append(((170, 170, 170), "default XQC configuration, one seed (thin dashed grey)"))
    for k, (colour, text) in enumerate(legend):
        y = upper + 8 + 16 * k
        d.line([(left + 8, y + 6), (left + 30, y + 6)], fill=colour, width=3)
        d.text((left + 36, y), text, fill="black", font=small)
    img.save(path)
    return path


class OpenRouterModel:
    """The same interface as Model, served by OpenRouter's OpenAI-compatible endpoint."""
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, name, provider, key_file, max_side, timeout=600, retries=5):
        key_file = os.path.expanduser(key_file)
        with open(key_file) as f:
            self.key = f.read().strip()
        if not self.key:
            raise SystemExit(f"{key_file} is empty")
        if any(m in name.lower() for m in ("deepseek", "qwen", "yi-", "internlm", "glm", "baichuan", "minimax", "kimi")):
            raise SystemExit(f"model {name!r} is not allowed (no Chinese-origin models)")
        self.name, self.provider, self.max_side = name, provider, max_side
        self.timeout, self.retries = timeout, retries
        self.cost = 0.0
        log(f"OpenRouter model {name}" + (f", provider {provider} only" if provider else ""))

    def _image_url(self, path):
        import base64
        import io
        from PIL import Image
        image = Image.open(path).convert("RGB")
        image.thumbnail((self.max_side, self.max_side))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def generate(self, prompt, image_paths, max_new_tokens, temperature, top_p):
        import urllib.error
        import urllib.request
        content = []
        for k, path in enumerate(image_paths, 1):
            content += [{"type": "text", "text": f"Image {k}:"},
                        {"type": "image_url", "image_url": {"url": self._image_url(path)}}]
        content.append({"type": "text", "text": prompt})
        body = {"model": self.name, "max_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
                "usage": {"include": True}}
        if self.provider:
            body["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.retries):
            request = urllib.request.Request(self.URL, data=data, method="POST", headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "X-Title": "LLM-GE evidence repair"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    out = json.load(response)
                if "error" in out:
                    raise RuntimeError(str(out["error"])[:300])
                usage = out.get("usage") or {}
                self.cost += float(usage.get("cost") or 0.0)
                return out["choices"][0]["message"]["content"], usage.get("prompt_tokens")
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}: {exc.read()[:300]!r}"
                if exc.code in (400, 401, 402, 403, 404):
                    break  # not worth retrying
            except Exception as exc:  # noqa: BLE001 - network errors are retried
                last = repr(exc)[:300]
            time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"OpenRouter call failed: {last}")


_CLIP_LINE = re.compile(r"Images (\d+) to (\d+) are (\d+) frames of one episode(.*?), in time order, (\d+) ms apart\.")


def tile_frames(paths, out_path, cols=4):
    """One grid image of ``paths`` (left to right, top to bottom)."""
    from PIL import Image
    frames = [Image.open(p).convert("RGB") for p in paths]
    w, h = frames[0].size
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for k, frame in enumerate(frames):
        sheet.paste(frame.resize((w, h)), ((k % cols) * w, (k // cols) * h))
    sheet.save(out_path)
    return out_path


def tiled(request, work):
    """(prompt, images) with each clip's frames as one grid image and the prompt's image
    sentences rewritten to match: for providers that take few images per prompt."""
    evidence = request.get("evidence") or {}
    images = []
    if evidence.get("plot", True) and evidence.get("curves"):
        images.append(draw_curves(evidence, os.path.join(work, "curves.png")))
    for k, clip in enumerate(evidence.get("clips", [])):
        images.append(tile_frames(clip["frames"], os.path.join(work, f"clip{k}.png")))
    counter = iter(range(2 if evidence.get("plot", True) else 1, 100))

    def sentence(m):
        return (f"Image {next(counter)} is a grid of {m.group(3)} frames of one episode{m.group(4)}, in time "
                f"order left to right and top to bottom, {m.group(5)} ms apart.")
    return _CLIP_LINE.sub(sentence, request["prompt"]), images


def images_for(request, work):
    evidence = request.get("evidence")
    if not evidence:
        return []
    images = []
    if evidence.get("plot", True):
        images.append(draw_curves(evidence, os.path.join(work, "curves.png")))
    for clip in evidence.get("clips", []):
        images += list(clip["frames"])
    missing = [p for p in images if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} evidence images missing, e.g. {missing[0]}")
    if len(images) != evidence.get("n_images", len(images)):
        raise RuntimeError(f"{len(images)} images, the prompt describes {evidence.get('n_images')}")
    return images


