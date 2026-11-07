"""Write the seed gene of a multi-aux run: the XQC seed plus a reward-weight chunk.

    python src/make_multiaux_seed.py --library sota/XQC/aux_libraries/hand_walker2d.json \\
        --total 10 --out <run dir>/seed_network.py
    export LLMGE_MULTI_AUX=1 LLMGE_SEED=xqc LLMGE_SEED_NETWORK=<run dir>/seed_network.py \\
        LLMGE_AUX_LIBRARY=sota/XQC/aux_libraries/hand_walker2d.json

The gene is sota/XQC/llmge/network.py (header, architecture and XQC chunks,
unchanged) followed by a third "# --OPTION--" chunk whose
get_reward_kwargs() gives every library component the weight total / K, in
library order. Each gene descends from this file and keeps its keys, so the
library is checked here (names, sandbox, state-only for PBRS) rather than
failing in every training job later. The chunk's NOTE records the library's
name and sha256, which every descendant then carries.

--total defaults to LLMGE_AUX_INIT_TOTAL (10, as run_options.AUX_INIT_TOTAL):
XQC normalises the summed reward by the running scale of its return, so only
the ratio of shaping to base reward matters, and evolution moves the weights
from there (src/aux_weights.py).
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import aux_weights  # noqa: E402

BASE_GENE = os.path.join(REPO_ROOT, "sota", "XQC", "llmge", "network.py")
# Standalone copy of the sandbox (numpy only); the one under xqc/envs would
# import the xqc.envs package, which needs gymnasium and dm_control.
SANDBOX = os.path.join(REPO_ROOT, "sota", "MujocoRL", "aux_reward_sandbox.py")

NOTE = """\
# -- NOTE --
# Reward-weight gene of a multi-aux run (LLMGE_MULTI_AUX). get_reward_kwargs()
# returns one weight in [0, 100] per component of the run's aux-reward library
# ({library}, sha256 {sha}, {k} components). Training adds the
# weighted sum of the components' shaping terms (LLMGE_AUX_MODE: PBRS or bonus)
# to the reward; fitness is still the plain environment return.
# This chunk is never shown to the LLM: src/aux_weights.py mutates and crosses
# the weights numerically. Seed: {total:g} split equally over the components.
# -- NOTE --
"""


def _reads_action(code):
    # Same rule as multi_aux.validate_component_spec for PBRS potentials.
    return any(isinstance(n, ast.Name) and n.id == "action" and isinstance(n.ctx, ast.Load)
               for n in ast.walk(ast.parse(code)))


def check_library(path, mode):
    """Component names of the library, after the checks training would make."""
    names = aux_weights.library_names(path)
    spec = importlib.util.spec_from_file_location("_aux_reward_sandbox", SANDBOX)
    sandbox = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sandbox)
    with open(path, encoding="utf-8") as fh:
        components = json.load(fh)["components"]
    for comp in components:
        code = comp.get("code")
        ok, reason = sandbox.validate_aux_reward_code(code if isinstance(code, str) else "")
        if not ok:
            raise aux_weights.RewardChunkError(f"{path}: component {comp['name']}: {reason}")
        if mode == "pbrs" and _reads_action(code):
            raise aux_weights.RewardChunkError(
                f"{path}: component {comp['name']} reads `action`; PBRS potentials are state-only")
    return names


def seed_gene_text(base_text, library_path, total, names):
    """The seed gene: ``base_text`` plus the reward-weight chunk."""
    if any(aux_weights.is_reward_chunk(p) for p in aux_weights.split_gene(base_text)):
        raise aux_weights.RewardChunkError("the base gene already has a get_reward_kwargs() chunk")
    with open(library_path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()[:12]
    weights = aux_weights.seed_weights(names, total)
    note = NOTE.format(library=os.path.basename(library_path), sha=sha, k=len(names), total=total)
    chunk = (f"\n\n{note}\n# ==========================\n# === Reward Weight Gene ===\n"
             f"# ==========================\n\n{aux_weights.render_function(weights)}")
    return base_text.rstrip("\n") + "\n\n" + aux_weights.OPTION_MARKER + chunk


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the multi-aux XQC seed gene")
    parser.add_argument("--library", required=True, help="aux-reward library JSON")
    parser.add_argument("--total", type=float,
                        default=float(os.environ.get("LLMGE_AUX_INIT_TOTAL", "10")),
                        help="sum of the seed's weights (default LLMGE_AUX_INIT_TOTAL or 10)")
    parser.add_argument("--out", required=True, help="seed gene to write (LLMGE_SEED_NETWORK)")
    parser.add_argument("--mode", choices=("pbrs", "bonus"),
                        default=(os.environ.get("LLMGE_AUX_MODE", "pbrs").strip().lower() or "pbrs"),
                        help="shaping mode the run uses (pbrs requires state-only components)")
    parser.add_argument("--base", default=BASE_GENE, help="XQC gene to extend")
    parser.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = parser.parse_args(argv)

    names = check_library(args.library, args.mode)
    with open(args.base, encoding="utf-8") as fh:
        text = seed_gene_text(fh.read(), args.library, args.total, names)
    weights = aux_weights.check_seed_gene_text(text, names)
    if os.path.exists(args.out) and not args.force:
        with open(args.out, encoding="utf-8") as fh:
            if fh.read() != text:
                sys.exit(f"{args.out} exists with different content; pass --force to replace it "
                         "(only before the run starts: every gene descends from it)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"Wrote {args.out}: {len(names)} components, weights {weights}")


if __name__ == "__main__":
    main()
