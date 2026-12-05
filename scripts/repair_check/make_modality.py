"""Variants of the no-focus+default V prompts that change only the evidence: plot only, frames only, black frames."""
import json, os, re, struct, sys, zlib
src_dir = sys.argv[1]           # .../variants/nofocus_default
out_root = os.path.dirname(src_dir)
V = [l.strip() for l in open(os.path.join(src_dir, "requests_V.txt")) if l.strip()]
CLIP = re.compile(r"Images \d+ to \d+ are \d+ frames of one episode.*?ms apart\.\n?")
LEGS = "In the frames the robot moves to the right; its RIGHT leg is blue and its LEFT leg is red.\n"
PLOT = re.compile(r"Image 1 is a plot of the evaluation return during that training:.*?\n")

def black_png(path, w=448, h=448):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    raw = (b"\x00" + b"\x00" * (3 * w)) * h
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return path

for variant in ("plotonly", "framesonly", "blackframes"):
    out = os.path.join(out_root, "nofocus_default_" + variant)
    os.makedirs(out, exist_ok=True)
    black = black_png(os.path.join(out, "black.png"))
    lst = []
    for p in V:
        r = json.load(open(p)); ev = r["evidence"]
        prompt = r["prompt"]
        assert PLOT.search(prompt) and CLIP.search(prompt), r["id"]
        if variant == "plotonly":
            prompt = CLIP.sub("", prompt).replace(LEGS, "").replace("Look at every image", "Look at the image")
            ev["clips"], ev["n_images"] = [], 1
        elif variant == "framesonly":
            prompt = PLOT.sub("", prompt)
            ev["plot"], ev["n_images"] = False, ev["n_images"] - 1
        else:
            for clip in ev["clips"]:
                clip["frames"] = [black] * len(clip["frames"])
        r["prompt"], r["evidence"], r["id"] = prompt, ev, r["id"].replace("_nofocus_default", "") + "_" + variant
        q = os.path.join(out, r["id"] + ".json"); json.dump(r, open(q, "w")); lst.append(q)
    open(os.path.join(out, "list_maverick.txt"), "w").write("\n".join(lst) + "\n")
    print(variant, len(lst))
