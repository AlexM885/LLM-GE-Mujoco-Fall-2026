"""Evidence about a trained parent for the mutation prompt (LLMGE_MUTATION_EVIDENCE=vlm).

A gene job with LLMGE_GENE_CAPTURE=1 leaves, in the gene's XQC run directory,
eval.csv (evaluation return of every seed during training) and
capture/capture.json (train_xqc_gene.py: 16 frames of one episode of its best
and of its worst seed). :func:`build` turns them into

* ``request``: what the LLM-spool request carries (curves, reference line,
  absolute frame paths) so that scripts/multiaux/llm_sidecar.py can draw the
  plot and attach the images, and
* ``prompt_block``: the text that tells the model what each image is.

Image order, fixed here and followed by the sidecar: 1 = learning-curve plot
(if ``request["plot"]``), then every clip's frames in the order of
``request["clips"]``.

LLMGE_EVIDENCE_PARTS (comma list, default ``plot,frames``) chooses what the
block holds besides the score sentence, which is always there:
``default`` one sentence with the default configuration's score, ``table``
every seed's evaluation returns as numbers, ``plot`` the learning-curve image,
``frames`` the rollout frames. ``default`` alone is the text-only control
(one line about the parent, no image).

Protocol: scripts/multiaux/VLMLOOP.md.
"""

import csv
import json
import os

#: Mean evaluation return of the unmodified XQC default configuration (the seed
#: gene's settings), 40 seeds: multiaux stage2b/control/seed{10,20} and
#: auxconf/control/seed{30,40}. The dashed reference line of the plot.
DEFAULT_REFERENCE = {
    "Walker2d-v5": {25000: 602, 50000: 2585, 75000: 3883, 100000: 3722, 125000: 4224, 150000: 4188,
                    175000: 4666, 200000: 4755, 225000: 5141, 250000: 5133, 275000: 5376, 300000: 5001},
}


def xqc_runs_root():
    """Where XQC gene runs live (the rule of sota/XQC/pace/env.sh, as in vlm_loop.py)."""
    if os.environ.get("XQC_RUNS"):
        return os.environ["XQC_RUNS"]
    base = os.environ.get("XQC_BASE") or os.path.join(
        os.path.realpath(os.path.expanduser("~/scratch")), "xqc-baseline")
    return os.path.join(base, "runs")


def gene_run_dir(gene_id):
    return os.path.join(xqc_runs_root(), "llmge", gene_id)


def read_curves(eval_csv):
    """{seed: [[env_step, return], ...]} from a run's eval.csv, steps ascending."""
    curves = {}
    with open(eval_csv, newline="") as f:
        for row in csv.DictReader(f):
            curves.setdefault(int(row["seed"]), []).append([int(row["env_step"]), float(row["return"])])
    return {seed: sorted(points) for seed, points in sorted(curves.items())}


def _episode_sentence(clip):
    steps = clip["frame_steps"]
    shown = f"steps {steps[0]} to {steps[-1]}" if steps else "no steps"
    if clip["terminated"]:
        if clip.get("clip_source") == "tail":
            return (f"this episode ended in a fall after {clip['episode_steps']} steps, and the frames "
                    f"are the last {len(steps)} before the fall")
        return f"this episode ended in a fall after {clip['episode_steps']} steps; the frames show {shown}"
    return f"this episode ran the full {clip['episode_steps']} steps; the frames show {shown}"


def reference_run():
    """(gene id, curves, score) of LLMGE_EVIDENCE_REFERENCE, or None.

    LLMGE_EVIDENCE_REFERENCE names a gene trained like every gene of the run
    (same budget), normally the unmodified seed gene. Its seeds are then drawn
    in grey behind the parent's, so the model can tell what an ordinary gene's
    curves look like: seeds of the default configuration also swing between
    evaluations. The thick reference line stays DEFAULT_REFERENCE, the mean of
    40 seeds: ten seeds are too few to fix the default's level (sd of a
    10-seed score is about 490).
    """
    name = os.environ.get("LLMGE_EVIDENCE_REFERENCE", "").strip()
    if not name:
        return None
    run_dir = gene_run_dir(name)
    try:
        curves = read_curves(os.path.join(run_dir, "eval.csv"))
        with open(os.path.join(run_dir, "descriptors.json")) as f:
            per_seed = json.load(f)["mean_return_per_seed"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"LLMGE_EVIDENCE_REFERENCE={name}: unusable ({exc!r}); falling back to the fixed mean", flush=True)
        return None
    return name, curves, sum(per_seed) / len(per_seed)


PARTS = ("default", "table", "plot", "frames")


def parts():
    """The evidence parts of LLMGE_EVIDENCE_PARTS, in PARTS order."""
    raw = os.environ.get("LLMGE_EVIDENCE_PARTS", "").strip() or "plot,frames"
    chosen = [p.strip() for p in raw.split(",") if p.strip()]
    unknown = [p for p in chosen if p not in PARTS]
    if unknown:
        raise ValueError(f"LLMGE_EVIDENCE_PARTS={raw!r}: unknown part(s) {unknown}; expected a list of {PARTS}")
    return tuple(p for p in PARTS if p in chosen)


def curve_table(curves, reference):
    """The learning curves as text: one row per evaluation, one column per seed."""
    seeds = sorted(curves)
    by = {s: {int(step): value for step, value in curves[s]} for s in seeds}
    steps = sorted({step for s in seeds for step in by[s]})
    reference = {int(k): v for k, v in (reference or {}).items()}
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


def build(gene_id, run_dir=None):
    """Evidence for ``gene_id``, or None (with the reason printed) if it has none."""
    run_dir = run_dir or gene_run_dir(gene_id)
    eval_csv = os.path.join(run_dir, "eval.csv")
    capture_json = os.path.join(run_dir, "capture", "capture.json")
    if not (os.path.isfile(eval_csv) and os.path.isfile(capture_json)):
        print(f"No evidence for {gene_id}: missing eval.csv or capture/capture.json under {run_dir}", flush=True)
        return None
    try:
        curves = read_curves(eval_csv)
        with open(capture_json) as f:
            capture = json.load(f)
        clips = []
        for clip in capture["clips"]:
            frames = [os.path.join(run_dir, "capture", rel) for rel in clip["frames"]]
            if not frames or not all(os.path.isfile(p) for p in frames):
                raise FileNotFoundError(f"frames of the {clip['role']} seed are missing")
            clips.append({**clip, "frames": frames})
        if not curves or not clips:
            raise ValueError("no curves or no clips")
    except (OSError, ValueError, KeyError) as exc:
        print(f"No evidence for {gene_id}: {exc!r}", flush=True)
        return None

    stride_ms = round(capture["clip"]["stride"] * capture.get("dt", 0.008) * 1000)
    chosen = parts()
    level = DEFAULT_REFERENCE.get(capture.get("env"), {})
    reference = reference_run() if "plot" in chosen else None
    if reference and reference[0] != gene_id:
        plot_line = ("Image 1 is a plot of the evaluation return during that training: one thin coloured line "
                     "per seed and their mean in black. Behind them, in grey, is the unmodified default XQC "
                     f"configuration: {len(reference[1])} single seeds (thin dashed lines) and its mean over 40 "
                     "seeds (thick dashed). Single seeds of the default also swing between evaluations: judge "
                     "this gene against the grey lines, not against a smooth curve.")
    else:
        reference = None
        plot_line = ("Image 1 is a plot of the evaluation return during that training: one thin line per seed, "
                     "their mean in black, and as a dashed grey line the mean of the unmodified default XQC "
                     "configuration, for reference.")
    lines = [
        f"Evidence about how this gene performs. It was trained from scratch for {capture['timesteps']:,} "
        f"environment steps on {capture['num_seeds']} random seeds; its score (the mean final return over "
        f"the seeds) is {capture['mean_return']:,.0f}.",
    ]
    if "default" in chosen and capture["timesteps"] in level:
        lines.append("The unmodified default XQC configuration, trained the same way, scores about "
                     f"{level[capture['timesteps']]:,.0f} (mean over 40 seeds).")
    if "table" in chosen:
        lines.append(curve_table(curves, level))
    n_images = 0
    if "plot" in chosen:
        lines.append(plot_line)
        n_images = 1
    if "frames" in chosen:
        for clip in clips:
            first, last = n_images + 1, n_images + len(clip["frames"])
            lines.append(
                f"Images {first} to {last} are {len(clip['frames'])} frames of one episode of the trained policy "
                f"of its {clip['role']} seed (seed {clip['seed_index']}, final return {clip['final_return']:,.0f}; "
                f"{_episode_sentence(clip)}), in time order, {stride_ms} ms apart.")
            n_images = last
        lines.append("In the frames the robot moves to the right; its RIGHT leg is blue and its LEFT leg is red.")
    else:
        clips = []
    lines.append({0: "Work out from this evidence what limits this gene.",
                  1: "Look at the image before you decide, and work out from this evidence what limits this gene."}
                 .get(n_images, "Look at every image before you decide, and work out from this evidence what "
                                "limits this gene."))
    request = {"gene_id": gene_id, "run_dir": run_dir, "env": capture.get("env"),
               "timesteps": capture["timesteps"], "num_seeds": capture["num_seeds"],
               "mean_return": capture["mean_return"], "curves": curves,
               "reference": level, "clips": clips, "plot": "plot" in chosen, "parts": list(chosen),
               "n_images": n_images}
    if reference:
        request["reference_curves"] = reference[1]
        request["reference_gene"] = reference[0]
    return {"request": request, "prompt_block": "\n".join(lines)}
