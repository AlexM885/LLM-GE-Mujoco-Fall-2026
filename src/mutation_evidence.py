"""Evidence about a trained parent for the mutation prompt (LLMGE_MUTATION_EVIDENCE=vlm).

A gene job with LLMGE_GENE_CAPTURE=1 leaves, in the gene's XQC run directory,
eval.csv (evaluation return of every seed during training) and
capture/capture.json (train_xqc_gene.py: 16 frames of one episode of its best
and of its worst seed). :func:`build` turns them into

* ``request``: what the LLM-spool request carries (curves, reference line,
  absolute frame paths) so that scripts/multiaux/llm_sidecar.py can draw the
  plot and attach the images, and
* ``prompt_block``: the text that tells the model what each image is.

Image order, fixed here and followed by the sidecar: 1 = learning-curve plot,
then every clip's frames in the order of ``request["clips"]``.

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
    lines = [
        f"Evidence about how this gene performs. It was trained from scratch for {capture['timesteps']:,} "
        f"environment steps on {capture['num_seeds']} random seeds; its score (the mean final return over "
        f"the seeds) is {capture['mean_return']:,.0f}.",
        "Image 1 is a plot of the evaluation return during that training: one thin line per seed, their "
        "mean in black, and as a dashed grey line the mean of the unmodified default XQC configuration, "
        "for reference.",
    ]
    first = 2
    for clip in clips:
        last = first + len(clip["frames"]) - 1
        lines.append(
            f"Images {first} to {last} are {len(clip['frames'])} frames of one episode of the trained policy "
            f"of its {clip['role']} seed (seed {clip['seed_index']}, final return {clip['final_return']:,.0f}; "
            f"{_episode_sentence(clip)}), in time order, {stride_ms} ms apart.")
        first = last + 1
    lines += [
        "In the frames the robot moves to the right; its RIGHT leg is blue and its LEFT leg is red.",
        "Look at every image before you decide. Work out from this evidence what limits this gene, and "
        "make the change that addresses it.",
    ]
    request = {"gene_id": gene_id, "run_dir": run_dir, "env": capture.get("env"),
               "timesteps": capture["timesteps"], "num_seeds": capture["num_seeds"],
               "mean_return": capture["mean_return"], "curves": curves,
               "reference": DEFAULT_REFERENCE.get(capture.get("env"), {}), "clips": clips,
               "n_images": first - 1}
    return {"request": request, "prompt_block": "\n".join(lines)}
