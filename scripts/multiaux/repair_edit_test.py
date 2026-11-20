#!/usr/bin/env python3
"""Which part of the parent evidence triggers the repair? (VLMLOOP.md, "Evidence parts")

Runs on this machine, like llm_sidecar.py: no cluster access, no training. It
re-asks the mutation of one failing parent with the evidence block of the
prompt cut down to one part at a time, and records what the model writes.

    python3 scripts/multiaux/repair_edit_test.py --work SIDECAR_WORK --parent OkYDP2 --out OUT \
        [--run vl_vlm_m1] [--draws-per-focus 2] [--workers 4] [--arms N,S,C,P,F,V]
    python3 scripts/multiaux/repair_edit_test.py --out OUT --report

The base prompts are the mutation requests the sidecar answered for that
parent in a finished run (SIDECAR_WORK/<request id>/request.json with its
curves and frames): real prompts of the loop, one per (stock template, focus)
the run drew. Every arm uses the same base prompts, so a draw differs between
arms only in the evidence block:

    N  no evidence block (the text arm of the run)
    S  one sentence with the gene's score, one with the default's score
    C  S + the evaluation returns of every seed as a table of numbers
    P  S + the learning-curve plot (1 image)
    F  S + the frames of the best and the worst seed (32 images)
    V  the run's own prompt, unchanged (plot + frames)

Second round, to tell the frames from their captions (arm F's captions give
each seed's return and say that the episode ended in a fall):

    K  S + the captions of F as sentences, no image
    B  F with every frame replaced by a black image of the same size
    X  S + the frames with a neutral caption (no return, no outcome)

Outcome, read from the returned code: does the child switch batch norm back
on (use_batch_norm=True)? For this parent that is the repair: see
--report, which also lists every arm's edits.
"""
import argparse
import ast
import concurrent.futures
import glob
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import llm_sidecar  # noqa: E402  (ask_claude: the call the loop's mutations went through)
import mutation_evidence  # noqa: E402  (the wording of the frame sentences)

ARMS = ("N", "S", "C", "P", "F", "V", "K", "B", "X")
FOCUS_MARK = "Focus of this mutation, drawn at random:"
EVIDENCE_MARK = "Evidence about how this gene performs."
DEFAULT_SENTENCE = ("The unmodified default XQC configuration, trained the same way, scores about {:,.0f} "
                    "(mean over 40 seeds).")
CLOSE_TEXT = "Work out from this evidence what limits this gene."
CLOSE_IMAGES = "Look at every image before you decide, and work out from this evidence what limits this gene."
LEGS = "In the frames the robot moves to the right; its RIGHT leg is blue and its LEFT leg is red."
_lock = threading.Lock()


def split_prompt(prompt):
    """(head, evidence lines, tail from the focus sentence on) of a run prompt with evidence."""
    a, b = prompt.index(EVIDENCE_MARK), prompt.index(FOCUS_MARK)
    return prompt[:a], prompt[a:b].rstrip("\n").split("\n"), prompt[b:]


def curve_table(evidence):
    """The learning curves as text: one row per evaluation, one column per seed."""
    curves = {int(s): pts for s, pts in evidence["curves"].items()}
    seeds = sorted(curves)
    steps = sorted({int(p[0]) for pts in curves.values() for p in pts})
    reference = {int(k): v for k, v in evidence.get("reference", {}).items()}
    by = {s: {int(p[0]): p[1] for p in curves[s]} for s in seeds}
    rows = ["Evaluation return during that training (rows: environment steps; one column per seed; then the "
            "mean of this gene's seeds; then the mean of the default configuration over 40 seeds, where known):",
            "step | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | default"]
    for step in steps:
        values = [by[s].get(step) for s in seeds]
        have = [v for v in values if v is not None]
        rows.append(f"{step} | " + " | ".join("-" if v is None else f"{v:.0f}" for v in values)
                    + f" | {sum(have) / len(have):.0f} | "
                    + (f"{reference[step]:.0f}" if step in reference else "-"))
    return "\n".join(rows)


def frame_lines(evidence, first):
    lines = []
    for clip in evidence["clips"]:
        last = first + len(clip["frames"]) - 1
        lines.append(
            f"Images {first} to {last} are {len(clip['frames'])} frames of one episode of the trained policy "
            f"of its {clip['role']} seed (seed {clip['seed_index']}, final return {clip['final_return']:,.0f}; "
            f"{mutation_evidence._episode_sentence(clip)}), in time order, 64 ms apart.")
        first = last + 1
    return lines


def caption_lines(evidence):
    """Arm K: what the frame captions of arm F say, with no image to point at."""
    return [f"One episode of the trained policy of its {clip['role']} seed (seed {clip['seed_index']}, final "
            f"return {clip['final_return']:,.0f}): "
            + mutation_evidence._episode_sentence(clip).split(", and the frames")[0].split("; the frames")[0] + "."
            for clip in evidence["clips"]]


def neutral_frame_lines(evidence, first):
    """Arm X: which images are which seed's episode, and nothing about how it went."""
    lines = []
    for clip in evidence["clips"]:
        last = first + len(clip["frames"]) - 1
        lines.append(f"Images {first} to {last} are {len(clip['frames'])} frames of one episode of the trained "
                     f"policy of its {clip['role']} seed, in time order, 64 ms apart.")
        first = last + 1
    return lines


def black_copy(path, out_dir):
    """A black RGB PNG of the size of ``path`` (arm B), written once per size."""
    import struct
    import zlib
    with open(path, "rb") as f:
        header = f.read(24)
    width, height = struct.unpack(">II", header[16:24])
    out = os.path.join(out_dir, f"black_{width}x{height}.png")
    if not os.path.isfile(out):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
        raw = (b"\x00" + b"\x00" * (3 * width)) * height
        os.makedirs(out_dir, exist_ok=True)
        with open(out, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return out


def build(arm, base, work):
    """(prompt, image paths) of ``arm`` for one base request."""
    request = base["request"]
    evidence = request["evidence"]
    head, ev_lines, tail = split_prompt(request["prompt"])
    rid_dir = os.path.join(work, request["id"])
    plot = os.path.join(rid_dir, "curves.png")
    frames = [os.path.join(rid_dir, "frames", p.lstrip("/")) for clip in evidence["clips"] for p in clip["frames"]]
    score = ev_lines[0]
    level = evidence["reference"].get(str(evidence["timesteps"]), evidence["reference"].get(evidence["timesteps"]))
    default = DEFAULT_SENTENCE.format(float(level))
    if arm == "N":
        return head + tail, []
    if arm == "V":
        return request["prompt"], [plot] + frames
    if arm == "S":
        block, images = [score, default, CLOSE_TEXT], []
    elif arm == "C":
        block, images = [score, default, curve_table(evidence), CLOSE_TEXT], []
    elif arm == "P":
        block, images = [score, default, ev_lines[1], CLOSE_IMAGES.replace("every image", "the image")], [plot]
    elif arm == "F":
        block, images = [score, default] + frame_lines(evidence, 1) + [LEGS, CLOSE_IMAGES], frames
    elif arm == "K":
        block, images = [score, default] + caption_lines(evidence) + [CLOSE_TEXT], []
    elif arm == "B":
        black = black_copy(frames[0], os.path.join(work, "..", "black"))
        block, images = [score, default] + frame_lines(evidence, 1) + [LEGS, CLOSE_IMAGES], [black] * len(frames)
    elif arm == "X":
        block, images = [score, default] + neutral_frame_lines(evidence, 1) + [LEGS, CLOSE_IMAGES], frames
    else:
        raise ValueError(arm)
    missing = [p for p in images if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    return head + "\n".join(block) + "\n" + tail, images


def settings(text):
    """{function: {key: value}} of the code block in a model answer, or None."""
    m = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    if not m:
        return None
    try:
        tree = ast.parse(m.group(1))
    except SyntaxError:
        return None
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.body and isinstance(node.body[-1], ast.Return):
            value = node.body[-1].value
            try:
                if isinstance(value, ast.Call):
                    out[node.name] = {kw.arg: ast.literal_eval(kw.value) for kw in value.keywords}
                else:
                    out[node.name] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return None
    return out


def parent_settings(prompt):
    return settings(prompt[prompt.index("```python"):])


def reason(text):
    m = re.search(r"#\s*reason:\s*(.*)", text or "")
    return m.group(1).strip() if m else ""


def load_bases(work, parent, run):
    bases = []
    for path in sorted(glob.glob(os.path.join(work, "*", "request.json"))):
        with open(path) as f:
            request = json.load(f)
        if request.get("run") == run and request.get("evidence") and request.get("parent", "").endswith(parent):
            bases.append({"request": request})
    return bases


def plan(bases, draws_per_focus):
    """Draws: every focus the run drew, draws_per_focus times, cycling over its base prompts."""
    by_focus = {}
    for base in bases:
        by_focus.setdefault(base["request"]["focus"], []).append(base)
    draws = []
    for focus in sorted(by_focus):
        for k in range(draws_per_focus):
            draws.append((f"{focus}{k}", by_focus[focus][k % len(by_focus[focus])]))
    return draws


def one(arm, name, base, args):
    out = os.path.join(args.out, f"{arm}_{name}.json")
    if os.path.isfile(out):
        return
    prompt, images = build(arm, base, args.work)
    text, info = None, {}
    for attempt in range(args.retries):
        try:
            text, info = llm_sidecar.ask_claude(prompt, images, args.model, args.effort, args.timeout)
        except Exception as exc:  # timeout or a failed call: try again
            info = {"error": repr(exc)}
        if text and settings(text) is not None:
            break
        time.sleep(15 * (attempt + 1))
    record = {"arm": arm, "draw": name, "focus": base["request"]["focus"], "base": base["request"]["id"],
              "parent": base["request"]["parent"], "n_images": len(images), "prompt": prompt,
              "text": text, "info": info, "model": args.model, "effort": args.effort}
    with open(out + ".tmp", "w") as f:
        json.dump(record, f, indent=1)
    os.replace(out + ".tmp", out)
    with _lock:
        child = settings(text) or {}
        bn = child.get("get_architecture_kwargs", {}).get("use_batch_norm")
        print(f"{arm} {name}: batch norm {bn if bn is not None else 'unchanged'} | {reason(text)[:150]}", flush=True)


def fisher(a, b, c, d):
    """Two-sided Fisher exact p of the table [[a, b], [c, d]]."""
    from math import comb
    n, row, col = a + b + c + d, a + b, a + c
    p0 = comb(col, a) * comb(n - col, row - a) / comb(n, row)
    total = 0.0
    for x in range(max(0, row - (n - col)), min(row, col) + 1):
        p = comb(col, x) * comb(n - col, row - x) / comb(n, row)
        if p <= p0 * (1 + 1e-9):
            total += p
    return total


def report(args):
    records = []
    for path in sorted(glob.glob(os.path.join(args.out, "*_*.json"))):
        with open(path) as f:
            records.append(json.load(f))
    if not records:
        raise SystemExit(f"no records under {args.out}")
    parent = parent_settings(records[0]["prompt"])
    table = {}
    for r in records:
        child = settings(r["text"])
        row = table.setdefault(r["arm"], {"n": 0, "invalid": 0, "repaired": 0, "cost": 0.0, "rows": []})
        row["n"] += 1
        row["cost"] += (r["info"] or {}).get("cost_usd") or 0.0
        if child is None:
            row["invalid"] += 1
            continue
        merged = {fn: {**parent.get(fn, {}), **child.get(fn, {})} for fn in parent}
        changed = sorted(k for fn in parent for k in parent[fn] if merged[fn].get(k) != parent[fn][k])
        repaired = merged["get_architecture_kwargs"].get("use_batch_norm") is True
        row["repaired"] += repaired
        row["rows"].append((r["draw"], repaired, changed, reason(r["text"])))
    print(f"parent settings: {json.dumps(parent)}\n")
    print(f"{'arm':3s} {'answers':>7s} {'invalid':>7s} {'batch norm restored':>20s} {'cost $':>7s}")
    for arm in ARMS:
        if arm in table:
            t = table[arm]
            print(f"{arm:3s} {t['n']:7d} {t['invalid']:7d} {t['repaired']:12d} of {t['n'] - t['invalid']:<4d} {t['cost']:7.2f}")
    print("\ncontrasts on the share restored (Fisher exact, two-sided):")
    for a, b in (("S", "N"), ("V", "N"), ("V", "S"), ("C", "S"), ("P", "S"), ("F", "S"), ("P", "C"),
                 ("K", "S"), ("X", "S"), ("X", "B"), ("F", "B"), ("B", "K")):
        if a in table and b in table:
            ta, tb = table[a], table[b]
            na, nb = ta["n"] - ta["invalid"], tb["n"] - tb["invalid"]
            if na and nb:
                print(f"  {a} vs {b}: {ta['repaired']}/{na} vs {tb['repaired']}/{nb}, "
                      f"p = {fisher(ta['repaired'], na - ta['repaired'], tb['repaired'], nb - tb['repaired']):.4f}")
    for arm in ARMS:
        if arm in table:
            print(f"\n{arm}:")
            for draw, repaired, changed, why in sorted(table[arm]["rows"]):
                print(f"  {draw:20s} {'RESTORED' if repaired else 'not     '} changed: {', '.join(changed) or '-'}")
                print(f"      {why[:260]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", help="the sidecar's work directory (request.json, curves.png, frames per request)")
    ap.add_argument("--parent", default="OkYDP2", help="end of the parent's gene id")
    ap.add_argument("--run", default="vl_vlm_m1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--draws-per-focus", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write the prompts, call nothing")
    args = ap.parse_args()
    if args.report:
        return report(args)
    if not args.work:
        ap.error("--work is required")
    os.makedirs(args.out, exist_ok=True)
    bases = load_bases(args.work, args.parent, args.run)
    draws = plan(bases, args.draws_per_focus)
    arms = [a for a in args.arms.split(",") if a]
    print(f"{len(bases)} base prompts of parent ...{args.parent} in {args.run}; {len(draws)} draws x {len(arms)} arms",
          flush=True)
    if args.dry_run:
        for arm in arms:
            prompt, images = build(arm, draws[0][1], args.work)
            with open(os.path.join(args.out, f"prompt_{arm}.txt"), "w") as f:
                f.write(prompt)
            print(f"{arm}: {len(images)} images, {len(prompt)} characters")
        return
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(one, arm, name, base, args) for name, base in draws for arm in arms]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    report(args)


if __name__ == "__main__":
    main()
