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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from repair_vlm import SYSTEM_PROMPT, DEFAULT_MODEL, log, draw_curves, OpenRouterModel, images_for, tiled  # noqa: E402,F401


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


def answer(model, request, keep, args):
    rid = request["id"]
    work = os.path.join(keep, rid)
    os.makedirs(work, exist_ok=True)
    start = time.time()
    try:
        prompt, images = (tiled(request, work) if args.tile and request.get("evidence")
                          else (request["prompt"], images_for(request, work)))
        text, n_in = model.generate(prompt, images, max(int(request.get("max_new_tokens", 850)),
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
    ap.add_argument("--provider", default="parasail", help="OpenRouter provider to pin ('' = let OpenRouter route)")
    ap.add_argument("--key-file", default="~/.config/openrouter_key")
    ap.add_argument("--tile", action="store_true", help="each clip's frames as one grid image (few-image providers)")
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
