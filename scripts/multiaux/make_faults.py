#!/usr/bin/env python3
"""Broken parents for the repair test (scripts/multiaux/VLMLOOP.md, "Repair test").

    python3 scripts/multiaux/make_faults.py --models sota/XQC/llmge/models --out DIR \
        --base A=<gene id> [--base B=<gene id> ...] [--prefix rf] [--faults name,name,...]

For every base gene (a gene that trains well) and every fault below, writes
models/network_<prefix><base letter><fault number, 2 digits>.py: the base
gene with that one setting changed to a legal but harmful value, the kind of
edit a mutation can make (every value is inside the ranges of
templates/Mujoco/XQC_ConstantRules_gene.txt). DIR/faults.tsv lists gene id,
base letter, base gene, fault, and the changed keys with their base and fault
values (JSON). A fault whose value the base already has is skipped.

Whether a fault really breaks training is not assumed: the parents are
trained like any gene and the test keeps those scoring below the triage
threshold (repairtest.sbatch).

Standard library only.
"""
import argparse
import ast
import json
import os
import re

#: name -> {key: harmful value}. Order fixes the fault numbers; append only.
FAULTS = (
    ("bn_off", {"use_batch_norm": False}),
    ("actor_lr_high", {"actor_lr": 0.01}),
    ("critic_lr_high", {"critic_lr": 0.01}),
    ("actor_lr_low", {"actor_lr": 1e-06}),
    ("critic_lr_low", {"critic_lr": 1e-06}),
    ("temperature_high", {"init_temperature": 10.0}),
    ("tau_one", {"tau": 1.0}),
    ("policy_delay_10", {"policy_delay": 10}),
    ("actor_tiny", {"hidden_dims_actor": [8]}),
    ("critic_tiny", {"hidden_dims_critic": [16]}),
    ("batch_16", {"batch_size": 16}),
    ("lr_end_high", {"lr_end": 0.01}),
    ("wn_off", {"use_weight_norm": False}),
    ("ln_for_bn", {"use_batch_norm": False, "use_layer_norm": True}),
)
FUNCTIONS = ("get_architecture_kwargs", "get_xqc_kwargs")


def settings(source):
    """{key: value} over both gene functions of a gene file."""
    out = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            value = node.body[-1].value
            if isinstance(value, ast.Call):
                out.update({kw.arg: ast.literal_eval(kw.value) for kw in value.keywords})
            else:
                out.update(ast.literal_eval(value))
    return out


def set_key(source, key, value):
    """``source`` with the one line ``key=...,`` of a gene function set to ``value``."""
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)(.*?)(\s*,?\s*)$", re.M)
    new, count = pattern.subn(lambda m: f"{m.group(1)}{value!r}{m.group(3)}", source)
    if count != 1:
        raise ValueError(f"{key}: {count} lines match (expected one `{key}=...` line)")
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", action="append", required=True, metavar="LETTER=GENE_ID")
    ap.add_argument("--prefix", default="rf")
    ap.add_argument("--faults", default="", help="comma list of fault names (default: all)")
    args = ap.parse_args()

    names = [n for n in args.faults.split(",") if n] or [n for n, _ in FAULTS]
    unknown = sorted(set(names) - {n for n, _ in FAULTS})
    if unknown:
        raise SystemExit(f"unknown fault(s): {unknown}")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for spec in args.base:
        letter, _, base_id = spec.partition("=")
        if not (len(letter) == 1 and letter.isalpha() and base_id):
            raise SystemExit(f"--base {spec!r}: expected LETTER=GENE_ID")
        with open(os.path.join(args.models, f"network_{base_id}.py")) as f:
            base_source = f.read()
        base = settings(base_source)
        for number, (name, change) in enumerate(FAULTS):
            if name not in names:
                continue
            if all(base.get(key) == value for key, value in change.items()):
                print(f"{letter} {name}: the base already has {change}; skipped")
                continue
            source = base_source
            for key, value in change.items():
                source = set_key(source, key, value)
            got = settings(source)
            assert all(got[key] == value for key, value in change.items()), (name, got)
            assert {k: v for k, v in got.items() if k not in change} == {k: v for k, v in base.items() if k not in change}
            gene_id = f"{args.prefix}{letter}{number:02d}"
            with open(os.path.join(args.models, f"network_{gene_id}.py"), "w") as f:
                f.write(source)
            rows.append((gene_id, letter, base_id, name, json.dumps(sorted(change)),
                         json.dumps({k: base.get(k) for k in sorted(change)}),
                         json.dumps({k: change[k] for k in sorted(change)})))
    with open(os.path.join(args.out, "faults.tsv"), "w") as f:
        for row in rows:
            f.write("\t".join(row) + "\n")
    print(f"{len(rows)} broken parents written; list: {os.path.join(args.out, 'faults.tsv')}")
    for row in rows:
        print("  " + "  ".join(row[:1] + row[3:4] + row[5:]))


if __name__ == "__main__":
    main()
