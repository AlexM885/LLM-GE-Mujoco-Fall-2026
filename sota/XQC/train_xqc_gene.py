"""Train and evaluate one LLM-GE XQC gene; write the standard LLM-GE results CSV.

Same command-line contract as sota/MujocoRL/train_rl.py, so run_improved.py can
launch it with EVAL_RUNLINE:

    python train_xqc_gene.py -network models.network_<gene_id> -timesteps 100000 -num_seeds 3

1. Loads llmge/models/network_<gene_id>.py, checks ALGO == "xqc", and validates every
   key of get_architecture_kwargs() | get_xqc_kwargs() against ALLOWED (type + range).
   With LLMGE_XQC_COST_CAP=<k> set, a gene whose training cost is over k times the
   seed's is shrunk until it fits (see relative_cost and fit_cost_cap).
2. Runs train_xqc.py with those keys as Hydra overrides (num_seeds trained batched,
   no checkpoints, final_descriptors=true, save_actor=true: the trained actors are
   kept in the run dir as actor.pkl, ~1 MB, so render_actor.py can film any gene;
   no intermediate evaluations and a GPU replay buffer, see gene_run_overrides()).
   Its output goes to train.log in the run dir, so a crash there never prints a
   traceback into this job's output.
3. Writes llmge/results/<gene_id>_results.csv with the columns run_improved.py and
   MAP-Elites read:  mean_reward,std_reward,train_time,param_count,mean_distance,
   mean_control_cost  (+ timesteps,num_seeds, then mean_return_forward,mean_return_ctrl,
   foot_contact_0,foot_contact_1 from llmge_descriptors.py; all numeric).
   mean_reward = mean over seeds of each seed's 10-episode deterministic return;
   std_reward = std of those per-seed means; param_count = actor parameters.
   Any failure writes the -999999 sentinel row instead, like train_rl.py.
4. With LLMGE_GENE_CAPTURE=1, films one episode of the gene's best and worst seed into
   <run dir>/capture (capture_evidence_rollout.py) for the evidence repair
   (docs/VLM_REPAIR_TIER.md). A failed capture never fails the gene.
"""

import os
import sys
import json
import time
import argparse
import subprocess
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
LLMGE_DIR = os.path.join(HERE, "llmge")
# Every column must be numeric: run_improved.py converts the whole row to float.
HEADER = ("mean_reward,std_reward,train_time,param_count,mean_distance,mean_control_cost,timesteps,num_seeds,"
          "mean_return_forward,mean_return_ctrl,foot_contact_0,foot_contact_1")
FAILED = -999999.0

AGENT_KEYS = {
    # architecture
    "hidden_dims_critic": ("dims", 1, 4096),
    "hidden_dims_actor": ("dims", 1, 4096),
    # XQC's categorical target is computed from exactly 2 critics (critic.py).
    "n_critics": (int, 2, 2),
    "use_batch_norm": (bool,),
    "use_weight_norm": (bool,),
    "use_layer_norm": (bool,),
    "pre_activation_bn": (bool,),
    "normalize_last_layer": (bool,),
    "skip_connections": (bool,),
    # optimisation
    "actor_lr": (float, 1e-6, 1e-2),
    "critic_lr": (float, 1e-6, 1e-2),
    "temp_lr": (float, 1e-6, 1e-2),
    "lr_end": (float, 1e-7, 1e-2),
    "tau": (float, 1e-4, 1.0),
    "policy_delay": (int, 1, 10),
    "init_temperature": (float, 1e-4, 10.0),
    "weight_decay": (float, 0.0, 1.0),
}
TOP_KEYS = {
    "batch_size": (int, 16, 2048),
    # Gradient updates per env step; capped since it multiplies GPU time.
    "updates_per_step": (int, 1, 4),
}


def validate(key, value, spec):
    kind = spec[0]
    if kind == "dims":
        if not (isinstance(value, (list, tuple)) and 1 <= len(value) <= 8
                and all(isinstance(v, int) and not isinstance(v, bool) and spec[1] <= v <= spec[2] for v in value)):
            raise ValueError(f"{key}={value!r}: expected 1-8 ints in [{spec[1]}, {spec[2]}]")
        return "[" + ",".join(str(v) for v in value) + "]"
    if kind is bool:
        # The XQC yaml writes these flags as 1/0, so accept those too.
        if not (isinstance(value, bool) or value in (0, 1)):
            raise ValueError(f"{key}={value!r}: expected True/False")
        return "true" if value else "false"
    if kind is int and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(f"{key}={value!r}: expected an int")
    if kind is float and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ValueError(f"{key}={value!r}: expected a number")
    if not spec[1] <= value <= spec[2]:
        raise ValueError(f"{key}={value!r}: outside [{spec[1]}, {spec[2]}]")
    return repr(float(value)) if kind is float else str(value)


def gene_values(path):
    """The gene's settings ({**get_architecture_kwargs(), **get_xqc_kwargs()}), checked."""
    spec = importlib.util.spec_from_file_location("gene", path)
    gene = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gene)
    if getattr(gene, "ALGO", None) != "xqc":
        raise ValueError(f"gene declares ALGO={getattr(gene, 'ALGO', None)!r}, expected 'xqc'")
    arch, hyper = gene.get_architecture_kwargs(), gene.get_xqc_kwargs()
    if not isinstance(arch, dict) or not isinstance(hyper, dict):
        raise ValueError("get_architecture_kwargs() and get_xqc_kwargs() must return dicts")
    values = {**arch, **hyper}
    for key, value in values.items():
        if key not in AGENT_KEYS and key not in TOP_KEYS:
            raise ValueError(f"unknown key {key!r}")
        validate(key, value, AGENT_KEYS.get(key) or TOP_KEYS[key])
    return values


# ---------------------------------------------------------------------------
# Training-cost cap. Packed genes on PACE take 5-8x the seed's time when the LLM
# raises batch size, updates per step and widths together (500k run, Nov 15), and
# a generation waits for its slowest gene.
# ---------------------------------------------------------------------------
#: XQC defaults for keys a gene leaves out (conf/agent/base_agent.yaml, conf/config.yaml).
COST_DEFAULTS = {"hidden_dims_critic": [512] * 4, "hidden_dims_actor": [256] * 4,
                 "batch_size": 256, "updates_per_step": 2}
#: Walker2d / HalfCheetah sizes and the categorical critic's 101 bins (xqc_learner.py).
#: Input and output layers are a small share of the cost, so other robots are close enough.
OBS_DIM, ACT_DIM, CRITIC_BINS = 17, 6, 101
SEED_GENE = os.path.join(LLMGE_DIR, "network.py")


def cost_cap():
    """LLMGE_XQC_COST_CAP as a number; 0 (unset) = no cap."""
    return float(os.environ.get("LLMGE_XQC_COST_CAP") or 0)


def _mlp_weights(in_dim, hidden, out_dim):
    dims = [in_dim, *hidden, out_dim]
    return sum(a * b for a, b in zip(dims, dims[1:]))


def _cost_parts(values):
    """(updates per env step, batch_size x weights per update) of a gene's settings."""
    v = {**COST_DEFAULTS, **values}
    weights = (2 * _mlp_weights(OBS_DIM + ACT_DIM, v["hidden_dims_critic"], CRITIC_BINS)
               + _mlp_weights(OBS_DIM, v["hidden_dims_actor"], 2 * ACT_DIM))
    return v["updates_per_step"], v["batch_size"] * weights


def relative_cost(values, seed):
    """Training time per env step of a gene, relative to the seed gene (seed = 1.0).

    Each update costs a roughly fixed overhead (GPU launches, Python) until the
    network is bigger than the seed's, after which batch_size x weights takes
    over. So: (updates_per_step ratio) x max(1, batch_size x weights ratio).
    """
    updates, work = _cost_parts(values)
    seed_updates, seed_work = _cost_parts(seed)
    return updates / seed_updates * max(1.0, work / seed_work)


def fit_cost_cap(values, seed, cap):
    """Shrink a gene until relative_cost(values, seed) <= cap.

    Each step cuts whichever of updates_per_step, batch_size and network size is
    furthest above the seed's: updates_per_step - 1, batch_size / 2, or every
    hidden width x 0.85 (floors 1, 16 and 16). Returns (new values, {key: (old, new)}).
    """
    v = dict(values)
    seed_v = {**COST_DEFAULTS, **seed}

    def get(key):
        return v.get(key, COST_DEFAULTS[key])

    def weights(vals):
        return _cost_parts({**vals, "batch_size": 1, "updates_per_step": 1})[1]

    while relative_cost(v, seed) > cap:
        updates, work = _cost_parts(v)
        candidates = []
        if updates > 1:
            candidates.append((updates / seed_v["updates_per_step"], "updates_per_step"))
        # Batch and widths only help while the update is bigger than the seed's.
        if work > _cost_parts(seed)[1]:
            if get("batch_size") > 16:
                candidates.append((get("batch_size") / seed_v["batch_size"], "batch_size"))
            dims = get("hidden_dims_critic") + get("hidden_dims_actor")
            if any(d > 16 for d in dims):
                candidates.append((weights(v) / weights(seed_v), "widths"))
        if not candidates:
            break
        _, what = max(candidates)
        if what == "updates_per_step":
            v["updates_per_step"] = updates - 1
        elif what == "batch_size":
            v["batch_size"] = max(16, get("batch_size") // 2)
        else:
            for key in ("hidden_dims_critic", "hidden_dims_actor"):
                v[key] = [max(16, int(round(d * 0.85))) for d in get(key)]
    changes = {k: (values.get(k, COST_DEFAULTS.get(k)), v[k]) for k in v
               if v[k] != values.get(k, COST_DEFAULTS.get(k))}
    return v, changes


def gene_overrides(path, report=None):
    """Hydra overrides for train_xqc.py and the settings they set, for one gene file.

    With LLMGE_XQC_COST_CAP set, an over-budget gene is shrunk first; report (a
    dict) then receives cost_before, cost_after, cap and the changed keys.
    """
    values = gene_values(path)
    cap = cost_cap()
    if cap:
        seed = gene_values(SEED_GENE)
        before = relative_cost(values, seed)
        values, changes = fit_cost_cap(values, seed, cap)
        if report is not None:
            report.update(cap=cap, cost_before=round(before, 3),
                          cost_after=round(relative_cost(values, seed), 3), changed=changes)
    overrides, config = [], {}
    for key, value in values.items():
        if key in AGENT_KEYS:
            overrides.append(f"agent.{key}={validate(key, value, AGENT_KEYS[key])}")
        else:
            overrides.append(f"{key}={validate(key, value, TOP_KEYS[key])}")
        config[key] = value
    return overrides, config


def gene_run_overrides(timesteps, eval_episodes):
    """train_xqc.py overrides shared by every gene trainer (this file and MESB's
    sota/MujocoRL/train_gene_xqc.py), so both train a gene identically.

    Speed settings, none of which changes what is learned:
    - No evaluations during or at the end of training: only the cheap step-1
      one runs. The gene's fitness comes from descriptors.json, which rolls out
      the final policy itself. LLMGE_XQC_EVAL_INTERVAL=<steps> brings the
      learning curve (eval.csv) back, e.g. 25000, final evaluation included.
    - Training metrics (train_metrics.jsonl) are computed once, at the end,
      instead of every 10k steps.
    - The replay buffer lives on the GPU (replay_buffer_on_device; same batches).
      LLMGE_XQC_REPLAY_ON_DEVICE=0 keeps it in numpy.
    - Compiled JAX functions are cached on disk and reused by later genes of
      the same network shape: $XQC_RUNS/jax_cache, or LLMGE_XQC_JAX_CACHE
      (a directory, or "off").
    """
    curve = "LLMGE_XQC_EVAL_INTERVAL" in os.environ
    eval_interval = int(os.environ.get("LLMGE_XQC_EVAL_INTERVAL", timesteps))
    on_device = os.environ.get("LLMGE_XQC_REPLAY_ON_DEVICE", "1") == "1"
    cache = os.environ.get("LLMGE_XQC_JAX_CACHE") or os.path.join(
        os.environ.get("XQC_RUNS", os.path.join(LLMGE_DIR, "runs")), "jax_cache")
    return [f"max_steps={timesteps}", f"eval_interval={min(eval_interval, timesteps)}",
            f"eval_episodes={eval_episodes}", f"start_training={min(5000, timesteps // 2)}",
            f"final_eval={'true' if curve else 'false'}", f"log_interval={timesteps}",
            "checkpoint_interval=0", "save_replay_buffer=false", "final_descriptors=true",
            "resume=never", "final_checkpoint=false", "save_actor=true",
            f"replay_buffer_on_device={'true' if on_device else 'false'}",
            "jax_cache_dir=''" if cache == "off" else f"jax_cache_dir='{cache}'"]


def write_results(gene_id, row, stats):
    results_dir = os.path.join(LLMGE_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{gene_id}_results.csv"), "w") as f:
        f.write(HEADER + "\n" + ",".join(str(v) for v in row))
    stats_dir = os.path.join(LLMGE_DIR, "stats")
    os.makedirs(stats_dir, exist_ok=True)
    with open(os.path.join(stats_dir, f"{gene_id}_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


#: Frames filmed per seed for the mutation evidence (LLMGE_GENE_CAPTURE=1):
#: steps 400, 408, ..., 520 of one episode (the last 16 before a fall if the
#: episode ends earlier), legs recoloured, as in scripts/multiaux/MUTATOR.md.
CAPTURE_CLIP = {"start": 400, "frames": 16, "stride": 8}


def capture_evidence(run_dir, env, per_seed, timesteps):
    """Film one episode of the best and of the worst seed into run_dir/capture.

    Writes capture/capture.json (read by src/mutation_evidence.py) once the
    clips exist. Runs before the results file is written, so a gene the
    controller can select as a parent already has its frames. Never fails the
    gene: any problem is printed and the gene keeps its results.
    """
    import shutil
    try:
        order = sorted(range(len(per_seed)), key=lambda i: per_seed[i])
        roles = [("best", order[-1])] + ([("worst", order[0])] if len(order) > 1 else [])
        cap_root = os.path.join(run_dir, "capture")
        os.makedirs(cap_root, exist_ok=True)
        child_env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
        clips, dt = [], 0.008
        for role, index in roles:
            out = os.path.join(cap_root, role)
            shutil.rmtree(out, ignore_errors=True)
            cmd = [sys.executable, os.path.join(HERE, "capture_evidence_rollout.py"), "--run-dir", run_dir,
                   "--seed-index", str(index), "--env", env, "--out-dir", out, "--episodes", "1",
                   "--max-steps", "1000", "--frame-mode", "clip", "--clip-start", str(CAPTURE_CLIP["start"]),
                   "--clip-frames", str(CAPTURE_CLIP["frames"]), "--clip-stride", str(CAPTURE_CLIP["stride"]),
                   "--recolor-legs", "--render-episodes", "1"]
            with open(os.path.join(cap_root, f"{role}.log"), "w") as log:
                proc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=child_env,
                                      timeout=1200)
            manifest_path = os.path.join(out, "manifest.json")
            if proc.returncode != 0 or not os.path.exists(manifest_path):
                print(f"capture of the {role} seed failed (exit {proc.returncode}); see {cap_root}/{role}.log")
                continue
            with open(manifest_path) as f:
                manifest = json.load(f)
            with open(os.path.join(out, "telemetry.json")) as f:
                episode = json.load(f)["episodes"][0]
            dt = episode.get("dt", dt)
            clips.append({"role": role, "seed_index": index, "final_return": per_seed[index],
                          "episode_return": episode["return"], "episode_steps": episode["steps"],
                          "terminated": bool(episode["terminated"]), "clip_source": episode.get("clip_source"),
                          "frame_steps": [fr["step"] for fr in manifest["frame_index"]],
                          "frames": [os.path.join(role, fr["file"]) for fr in manifest["frame_index"]]})
        if not clips:
            return
        record = {"gene_id": os.path.basename(run_dir), "env": env, "timesteps": timesteps,
                  "num_seeds": len(per_seed), "mean_return": sum(per_seed) / len(per_seed),
                  "per_seed_return": list(per_seed), "clip": CAPTURE_CLIP, "dt": dt, "clips": clips}
        tmp = os.path.join(cap_root, ".capture.json.tmp")
        with open(tmp, "w") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, os.path.join(cap_root, "capture.json"))
        print(f"capture: {', '.join(c['role'] + ' seed ' + str(c['seed_index']) for c in clips)} -> {cap_root}")
    except Exception as e:  # noqa: BLE001 - evidence is optional, the gene's results are not
        print(f"capture failed: {e!r}")


def main():
    parser = argparse.ArgumentParser(description="Train an LLM-GE XQC gene")
    parser.add_argument("-network", required=True, help='Module path like "models.network_XXXX"')
    parser.add_argument("-timesteps", type=int, default=100_000)
    parser.add_argument("-num_seeds", type=int, default=3)
    parser.add_argument("-eval_episodes", type=int, default=10)
    parser.add_argument("-eval_max_steps", type=int, default=1000, help="Unused; MuJoCo episodes are 1000 steps")
    parser.add_argument("-env", default="HalfCheetah-v4")
    parser.add_argument("-seed", type=int, default=0)
    args = parser.parse_args()

    gene_id = args.network.replace("models.network_", "")
    gene_path = os.path.join(LLMGE_DIR, "models", f"network_{gene_id}.py")
    runs_root = os.environ.get("XQC_RUNS", os.path.join(LLMGE_DIR, "runs"))
    run_dir = os.path.join(runs_root, "llmge", gene_id)
    start = time.time()
    stats = {"gene_id": gene_id, "algo": "xqc", "env": args.env, "timesteps": args.timesteps,
             "num_seeds": args.num_seeds, "run_dir": run_dir}

    def fail(message):
        train_time = time.time() - start
        stats.update(status="failed", error=message, train_time_sec=train_time, mean_reward=FAILED)
        write_results(gene_id, [FAILED, 0.0, train_time, 999999999, 0.0, 0.0, args.timesteps, args.num_seeds,
                                0.0, 0.0, 0.0, 0.0], stats)
        print(f"ERROR evaluating generated model: {message}")
        print(f"Mean reward: {FAILED}, Std: 0.0, Time: {train_time:.1f}s")
        print("Job Done")

    cost = {}
    try:
        overrides, config = gene_overrides(gene_path, report=cost)
    except Exception as e:
        return fail(f"invalid gene: {e!r}")
    stats["config"] = config
    if cost:
        stats["cost_cap"] = cost
        print(f"[cost cap] cost {cost['cost_before']}x seed (cap {cost['cap']}x)"
              + (f", shrunk to {cost['cost_after']}x: {cost['changed']}" if cost["changed"] else ""), flush=True)

    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "train_xqc.py"),
           f"env={args.env}", f"seed={args.seed}", f"num_seeds={args.num_seeds}", f"run_dir={run_dir}",
           *gene_run_overrides(args.timesteps, args.eval_episodes), *overrides]
    stats["command"] = " ".join(cmd)
    print("Running:", stats["command"], flush=True)
    log_path = os.path.join(run_dir, "train.log")
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    desc_path = os.path.join(run_dir, "descriptors.json")
    if proc.returncode != 0 or not os.path.exists(desc_path):
        with open(log_path) as f:
            tail = f.read()[-1500:].replace("Traceback", "Trace-back")
        print(tail)
        return fail(f"train_xqc.py exited {proc.returncode}; see {log_path}")

    with open(desc_path) as f:
        desc = json.load(f)
    per_seed = desc["mean_return_per_seed"]
    mean_reward = sum(per_seed) / len(per_seed)
    std_reward = (sum((r - mean_reward) ** 2 for r in per_seed) / len(per_seed)) ** 0.5
    train_time = time.time() - start
    row = [mean_reward, std_reward, train_time, desc["actor_params"], desc["mean_distance"],
           desc["mean_control_cost"], args.timesteps, args.num_seeds, desc["mean_return_forward"],
           desc["mean_return_ctrl"], desc["foot_contact_0"], desc["foot_contact_1"]]
    stats.update(status="ok", train_time_sec=train_time, mean_reward=mean_reward, std_reward=std_reward,
                 per_seed_return=per_seed, param_count=desc["actor_params"],
                 mean_distance=desc["mean_distance"], mean_control_cost=desc["mean_control_cost"],
                 mean_return_forward=desc["mean_return_forward"], mean_return_ctrl=desc["mean_return_ctrl"],
                 foot_geom_names=desc["foot_geom_names"],
                 foot_contact=[desc["foot_contact_0"], desc["foot_contact_1"]],
                 actor=os.path.join(run_dir, "actor.pkl"))
    if os.environ.get("LLMGE_GENE_CAPTURE", "").strip().lower() in ("1", "true", "yes", "on"):
        # Frames for the evidence repair (src/mutation_evidence.py). Before the results
        # file, so a gene the controller can pick as a parent already has them.
        capture_evidence(run_dir, args.env, per_seed, args.timesteps)
    write_results(gene_id, row, stats)
    print(f"Mean reward: {mean_reward}, Std: {std_reward}, Params: {desc['actor_params']}, "
          f"Distance: {desc['mean_distance']}, CtrlCost: {desc['mean_control_cost']}, Time: {train_time:.1f}s")
    print("Job Done")


if __name__ == "__main__":
    main()
