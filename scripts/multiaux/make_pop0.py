#!/usr/bin/env python3
"""A starting population drawn from the team's earlier LLM-GE runs (VLMLOOP.md).

    python3 scripts/multiaux/make_pop0.py OUT_DIR [N=10] [SEED=20261113] [N_BROKEN=0]

The pool is every saved Walker2d XQC gene under $XQC_RUNS/llmge that the team's
own loop trained (one seed, 500,000 steps: config.json + eval.csv). N of them
are drawn with a seeded generator, without looking at their returns. For each,
OUT_DIR/<k>_<gene id>.txt holds the gene as the code block an LLM would return
(both functions), which scripts/multiaux/spool_canned.py feeds to a controller
as its generation-0 "mutations" of the seed; OUT_DIR/sample.json lists the
draw with each gene's settings and its old single-seed returns.

N_BROKEN > 0 (the replication runs of VLMLOOP.md): that many of the drawn
genes, chosen by a second seeded generator (SEED + 1), each get one fault of
make_faults.py, drawn without replacement from the kinds that broke training
in the repair test (BREAKING). The text fed to the controller does not say
which genes were changed; sample.json does ("fault").
"""
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_faults import FAULTS  # noqa: E402

#: The faults whose parent scored below 2,250 on at least one base gene (VLMLOOP.md, repair test).
BREAKING = ("critic_lr_high", "actor_lr_low", "critic_lr_low", "temperature_high", "actor_tiny",
            "critic_tiny", "batch_16", "lr_end_high", "ln_for_bn")

ARCH = ("hidden_dims_critic", "hidden_dims_actor", "n_critics", "use_batch_norm", "use_weight_norm",
        "use_layer_norm", "pre_activation_bn", "normalize_last_layer", "skip_connections")
XQC = ("actor_lr", "critic_lr", "temp_lr", "lr_end", "tau", "policy_delay", "init_temperature", "weight_decay")
TOP = ("batch_size", "updates_per_step")


def block(name, values):
    lines = [f"def {name}():", "    return dict("]
    lines += [f"        {k}={v!r}," for k, v in values.items()]
    return "\n".join(lines + ["    )"])


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261113
    root = os.environ.get("XQC_RUNS") or os.path.join(
        os.path.realpath(os.path.expanduser("~/scratch")), "xqc-baseline", "runs")
    root = os.path.join(root, "llmge")
    pool = {}
    for gene in sorted(os.listdir(root)):
        cfg_path, eval_path = os.path.join(root, gene, "config.json"), os.path.join(root, gene, "eval.csv")
        if not (os.path.isfile(cfg_path) and os.path.isfile(eval_path)):
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        returns, seeds = {}, set()
        with open(eval_path, newline="") as f:
            for row in csv.DictReader(f):
                returns[int(row["env_step"])] = float(row["return"])
                seeds.add(row["seed"])
        env = cfg.get("env")
        env = env.get("name") if isinstance(env, dict) else env
        if len(seeds) != 1 or max(returns) != 500000 or env != "Walker2d-v5":
            continue
        agent = cfg["agent"]
        pool[gene] = {"architecture": {k: agent[k] for k in ARCH}, "xqc": {**{k: agent[k] for k in XQC},
                      **{k: cfg[k] for k in TOP}},
                      "old_single_seed_return": {s: returns.get(s) for s in (100000, 300000, 500000)}}
    chosen = random.Random(seed).sample(sorted(pool), n)
    n_broken = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    if n_broken:
        rng = random.Random(seed + 1)
        members = rng.sample(range(n), n_broken)
        kinds = rng.sample(BREAKING, len(BREAKING))
        for member in members:
            gene = chosen[member]
            for kind in kinds:
                change = dict(FAULTS)[kind]
                part = {k: ("architecture" if k in ARCH else "xqc") for k in change}
                if all(pool[gene][part[k]][k] == v for k, v in change.items()):
                    continue  # the gene already has this value: take the next kind
                for k, v in change.items():
                    pool[gene][part[k]][k] = v
                pool[gene]["fault"] = kind
                kinds.remove(kind)
                break
    os.makedirs(out, exist_ok=True)
    for k, gene in enumerate(chosen):
        text = (f"```python\n# reason: gene {k} of the starting population.\n"
                f"{block('get_architecture_kwargs', pool[gene]['architecture'])}\n\n\n"
                f"{block('get_xqc_kwargs', pool[gene]['xqc'])}\n```\n")
        with open(os.path.join(out, f"{k:02d}_{gene}.txt"), "w") as f:
            f.write(text)
    with open(os.path.join(out, "sample.json"), "w") as f:
        json.dump({"pool_size": len(pool), "seed": seed, "genes": {g: pool[g] for g in chosen}}, f, indent=1)
    print(f"pool {len(pool)} genes, drew {n} (seed {seed}) into {out}")
    for gene in chosen:
        print(f"  {gene}: old single-seed return at 100k {pool[gene]['old_single_seed_return'][100000]:.0f}, "
              f"at 500k {pool[gene]['old_single_seed_return'][500000]:.0f}; critic {pool[gene]['architecture']['hidden_dims_critic']}, "
              f"updates/step {pool[gene]['xqc']['updates_per_step']}, batch {pool[gene]['xqc']['batch_size']}"
              + (f"; FAULT {pool[gene]['fault']}" if pool[gene].get("fault") else ""))


if __name__ == "__main__":
    main()
