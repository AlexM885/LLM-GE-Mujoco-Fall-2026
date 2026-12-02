#!/usr/bin/env python3
"""Answer LLM-spool requests on the cluster with an open-weight VLM (Gemma 3 by default).

The evidence repair (docs/VLM_REPAIR_TIER.md, src/llm_mutation.py: evidence_repair) writes
each repair as a request file into LLMGE_REPAIR_SPOOL and waits for the answer. This script
runs as a GPU job on the cluster (scripts/vlm_spool_server.sbatch), loads the model once, and
answers every request without a response:

1. reads <spool>/requests/<id>.json; if it carries ``evidence`` (src/mutation_evidence.py),
   draws the learning-curve plot and loads the rollout frames listed in it;
2. runs the model once on [system prompt, then "Image k:" + image for each image (plot
   first, then the frames in the request's order), then the request's prompt];
3. writes <spool>/responses/<id>.json ({"generated_text": ...}), renamed into place, and a
   copy of request, answer and plot under --keep.

Requests older than --max-age-hours are skipped (their job has stopped waiting).

    python scripts/vlm_spool_server.py --spool DIR [--model DIR] [--keep DIR] [--max-hours 7.6]

--replay LIST --out DIR answers the request files listed in LIST (one path per line) into DIR
instead of the spool, skipping any already answered there; it is how a saved set of prompts is
put to another model.

--api openrouter sends each call to the same open-weight model hosted on OpenRouter instead of
loading it on a GPU (no GPU job needed; runs on a login node or anywhere with internet). The key
is read from --key-file (default ~/.config/openrouter_key) and never printed. --provider pins one
provider with fallbacks off, so every call is served the same way.
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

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


class Model:
    def __init__(self, name, max_side):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch, self.max_side, self.name = torch, max_side, name
        log(f"loading {name}")
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda").eval()
        log("model loaded:", torch.cuda.get_device_name(0),
            f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")

    def generate(self, prompt, image_paths, max_new_tokens, temperature, top_p):
        from PIL import Image
        content = []
        for k, path in enumerate(image_paths, 1):
            image = Image.open(path).convert("RGB")
            image.thumbnail((self.max_side, self.max_side))
            content += [{"type": "text", "text": f"Image {k}:"}, {"type": "image", "image": image}]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to("cuda")
        inputs = {k: (v.to(self.torch.bfloat16) if v.is_floating_point() else v) for k, v in inputs.items()}
        n_in = inputs["input_ids"].shape[-1]
        sample = temperature is not None and temperature > 0
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=sample,
                                      **({"temperature": temperature, "top_p": top_p} if sample else {}))
        text = self.processor.decode(out[0][n_in:], skip_special_tokens=True)
        return text, n_in


class OpenRouterModel:
    """The same interface as Model, served by OpenRouter's OpenAI-compatible endpoint."""
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, name, provider, key_file, max_side, timeout=600, retries=5):
        key_file = os.path.expanduser(key_file)
        with open(key_file) as f:
            self.key = f.read().strip()
        if not self.key:
            raise SystemExit(f"{key_file} is empty")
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


def answer(model, request, keep, args):
    rid = request["id"]
    work = os.path.join(keep, rid)
    os.makedirs(work, exist_ok=True)
    start = time.time()
    try:
        images = images_for(request, work)
        text, n_in = model.generate(request["prompt"], images, max(int(request.get("max_new_tokens", 850)),
                                                                  args.min_new_tokens),
                                    float(request.get("temperature", 0.2)), float(request.get("top_p", 0.15)))
        response = {"id": rid, "generated_text": text, "model": model.name, "n_images": len(images),
                    "input_tokens": n_in, "secs": round(time.time() - start, 1), "error": None}
    except Exception as exc:  # noqa: BLE001 - one bad request must not stop the server
        traceback.print_exc()
        response = {"id": rid, "generated_text": None, "model": model.name, "n_images": 0, "error": repr(exc)}
    with open(os.path.join(work, "request.json"), "w") as f:
        json.dump(request, f, indent=1)
    with open(os.path.join(work, "response.json"), "w") as f:
        json.dump(response, f, indent=1)
    return response


def write_atomic(path, obj):
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spool")
    ap.add_argument("--model", default=os.environ.get("LLMGE_REPAIR_VLM", DEFAULT_MODEL))
    ap.add_argument("--keep", help="where to keep request, plot and answer of every call")
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--max-hours", type=float, default=7.6, help="stop taking requests after this long")
    ap.add_argument("--max-age-hours", type=float, default=6.0)
    ap.add_argument("--max-side", type=int, default=896, help="longest image side given to the model")
    ap.add_argument("--min-new-tokens", type=int, default=1024)
    ap.add_argument("--api", choices=["openrouter"], help="call a hosted copy of the model instead of a local GPU")
    ap.add_argument("--provider", default="deepinfra", help="OpenRouter provider to pin ('' = let OpenRouter route)")
    ap.add_argument("--key-file", default="~/.config/openrouter_key")
    ap.add_argument("--replay", help="file listing request JSON paths to answer instead of the spool")
    ap.add_argument("--out", help="with --replay: directory for the answers")
    args = ap.parse_args()
    if args.api == "openrouter":
        name = args.model if "/" in args.model and not os.path.isdir(args.model) else DEFAULT_MODEL
        model = OpenRouterModel(name, args.provider or None, args.key_file, args.max_side)
    else:
        model = Model(args.model, args.max_side)
    start = time.time()

    if args.replay:
        os.makedirs(args.out, exist_ok=True)
        paths = [line.strip() for line in open(args.replay) if line.strip()]
        for k, path in enumerate(paths, 1):
            request = json.load(open(path))
            target = os.path.join(args.out, f"{request['id']}.json")
            if os.path.exists(target):
                continue
            response = answer(model, request, args.keep or os.path.join(args.out, "keep"), args)
            write_atomic(target, response)
            log(f"[{k}/{len(paths)}] {request['id']} {request.get('child', '')}: {response['n_images']} images, "
                f"{response.get('secs')} s, error {response['error']}"
                + (f", total cost ${model.cost:.3f}" if hasattr(model, "cost") else ""))
            if time.time() - start > args.max_hours * 3600:
                log("time is up"); break
        return

    req_dir, resp_dir = os.path.join(args.spool, "requests"), os.path.join(args.spool, "responses")
    claim_dir = os.path.join(args.spool, "claims")
    for d in (req_dir, resp_dir, claim_dir):
        os.makedirs(d, exist_ok=True)
    keep = args.keep or os.path.join(args.spool, "kept")
    log(f"serving {args.spool} with {args.model}")
    while time.time() - start < args.max_hours * 3600:
        served = 0
        for path in sorted(glob.glob(os.path.join(req_dir, "*.json"))):
            name = os.path.basename(path)
            if os.path.exists(os.path.join(resp_dir, name)):
                continue
            try:
                request = json.load(open(path))
            except (OSError, ValueError):
                continue
            if time.time() - request.get("created", time.time()) > args.max_age_hours * 3600:
                continue
            claim = os.path.join(claim_dir, name)
            try:  # one server per request, even with two servers on one spool
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getenv('SLURM_JOB_ID', os.getpid())}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue
            response = answer(model, request, keep, args)
            write_atomic(os.path.join(resp_dir, name), response)
            log(f"{request['id']} {request.get('operator', '?')} parent {request.get('parent')}: "
                f"{response['n_images']} images, {response.get('secs')} s, error {response['error']}"
                + (f", total cost ${model.cost:.3f}" if hasattr(model, "cost") else ""))
            served += 1
        if not served:
            time.sleep(args.poll)
    log("time is up; the next server job in the chain takes over")


if __name__ == "__main__":
    sys.exit(main())
