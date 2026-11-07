"""Numeric variation of the reward-weight chunk of multi-aux XQC genes.

In a multi-aux run (LLMGE_MULTI_AUX, src/cfg/run_options.py) every gene has a
chunk, written by src/make_multiaux_seed.py, that weights the components of
the run's fixed aux-reward library (sota/XQC/xqc/envs/multi_aux.py)::

    def get_reward_kwargs():
        return dict(
            upright=2.0,
            forward_speed=2.0,
        )

The LLM never sees or edits this chunk. Llama is shown one chunk at a time
with no training curves, so it has nothing to base a weight on, and an
arm whose weights were picked by an LLM would confound "did the VLM's
components help" with "did the LLM guess good numbers". The operators that
pick chunks (llm_mutation.py, llm_crossover_fixed.py, the EoT prompt in
run_improved.py) send this chunk here instead of to the LLM.

Mutation (mutate_weights), for each weight independently::

    w' = clip(w * exp(sigma * z) + ADDITIVE_FRACTION * sigma * s * e, 0, MAX_WEIGHT)
    z, e ~ N(0, 1);  s = mean weight of the gene (1.0 when all are 0)

* The log-normal factor is scale-free (0.1 and 10 move by the same ratio)
  and has median 1, so weights do not drift up or down by themselves.
  sigma is LLMGE_AUX_WEIGHT_SIGMA (default 0.5: a factor between 0.61 and
  1.65 two times in three).
* The additive term is small next to the gene's typical weight (its std is
  a tenth of the mean weight at sigma 0.5). It lets a weight at exactly 0
  come back (half of its mutations make it positive) and lets a small
  weight reach exactly 0 through the clip, so evolution can switch a
  component off and on again.
* Every weight changes, as an LLM rewrite of a chunk usually changes several
  values. A draw that leaves the rendered weights unchanged is redrawn, so
  a mutation never produces a clone that would spend a training job.
* sigma = 0 freezes the weights: llm_mutation.py then never picks this chunk
  (a fixed-weight control arm), see mutable_chunk_indices.

Crossover (crossover_weights) is uniform (Syswerda 1989): each weight comes
from parent x or parent y with probability 1/2. Children keep values that
were trained and selected, including exact zeros (a switched-off component);
mutation is what makes new values. If every weight happened to come from x
while the parents differ, one differing weight is taken from y, so the child
is never a copy of x.

Both draw from a numpy Generator seeded with sha256 of the child file's name
(rng_for), so a child's weights can be reproduced from its gene id. Rendering
replaces only the get_reward_kwargs() definition and keeps the rest of the
chunk (its NOTE, comments) byte for byte; values are written with 4
significant digits.

numpy only: importable without torch/transformers (tests, LLM jobs, driver).
"""

from __future__ import annotations

import ast
import hashlib
import json
import keyword
import math
import os
import re

import numpy as np

#: Marker between the chunks of a gene file (llm_utils.split_file).
OPTION_MARKER = "# --OPTION--"
REWARD_FN = "get_reward_kwargs"
#: Same values as sota/XQC/xqc/envs/multi_aux.py (which needs gymnasium, so
#: it cannot be imported here); sota/XQC/tests/test_multiaux_evolution.py
#: checks they stay equal.
MAX_WEIGHT = 100.0
MAX_COMPONENTS = 8
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
LIBRARY_SCHEMA = "aux-reward-library-v1"
#: Std of the additive mutation term, as a fraction of sigma * mean weight.
ADDITIVE_FRACTION = 0.2
SIGNIFICANT_DIGITS = 4
_MAX_REDRAWS = 100

# A line that starts a definition of the reward function. Matched on raw
# text, so a chunk that does not parse is still recognised (and then
# rejected loudly) instead of being handed to the LLM.
_REWARD_DEF_RE = re.compile(r"^[ \t]*def[ \t]+" + REWARD_FN + r"[ \t]*\(", re.MULTILINE)


class RewardChunkError(ValueError):
    """The reward-weight chunk (or the library it refers to) is unusable."""


# --------------------------------------------------------------------------- #
# Recognising and reading the chunk
# --------------------------------------------------------------------------- #
def is_reward_chunk(chunk: str) -> bool:
    """Whether a gene chunk defines get_reward_kwargs (and so never goes to an LLM)."""
    return bool(_REWARD_DEF_RE.search(chunk or ""))


def split_gene(text: str) -> list[str]:
    """Chunks of a gene file, exactly as llm_utils.split_file returns them."""
    return text.split(OPTION_MARKER)


def mutable_chunk_indices(parts: list[str], sigma: float) -> list[int]:
    """Chunks a mutation may pick: all but the header, minus frozen weights (sigma 0)."""
    indices = [i for i in range(1, len(parts)) if not (sigma == 0 and is_reward_chunk(parts[i]))]
    if not indices:
        raise RewardChunkError("gene has no chunk a mutation may change")
    return indices


def llm_chunk_pairs(parts_x: list[str], parts_y: list[str]) -> list[tuple[str, str, int]]:
    """(chunk of x, chunk of y, index) for every chunk an LLM may be shown (EoT)."""
    return [(x, y, i) for i, (x, y) in enumerate(zip(parts_x[1:], parts_y[1:]), start=1)
            if not (is_reward_chunk(x) or is_reward_chunk(y))]


def _number(node: ast.AST, key: str) -> float:
    # type(), not isinstance: True/False are ints too.
    if not (isinstance(node, ast.Constant) and type(node.value) in (int, float)):
        raise RewardChunkError(f"weight {key!r} must be a plain number literal, got "
                               f"{ast.unparse(node)!r}")
    value = float(node.value)
    if not (math.isfinite(value) and 0.0 <= value <= MAX_WEIGHT):
        raise RewardChunkError(f"weight {key}={node.value!r} is outside [0, {MAX_WEIGHT:g}]")
    return value


def _reward_function(chunk: str) -> ast.FunctionDef:
    try:
        tree = ast.parse(chunk)
    except SyntaxError as exc:
        raise RewardChunkError(f"reward chunk does not parse ({exc.msg}, line {exc.lineno})") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) \
            or tree.body[0].name != REWARD_FN:
        raise RewardChunkError(f"reward chunk must contain {REWARD_FN}() and nothing else "
                               "(comments aside)")
    fn = tree.body[0]
    args = fn.args
    if args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg \
            or fn.decorator_list:
        raise RewardChunkError(f"{REWARD_FN}() must take no arguments and have no decorators")
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        raise RewardChunkError(f"{REWARD_FN}() must be a single return statement")
    return fn


def parse_weights(chunk: str) -> dict[str, float]:
    """{component: weight} of a reward chunk, in the order written.

    Only ``return dict(name=number, ...)`` or ``return {"name": number, ...}``
    with plain non-negative number literals is accepted.
    """
    value = _reward_function(chunk).body[0].value
    pairs = []
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict" \
            and not value.args:
        for kw in value.keywords:
            if kw.arg is None:
                raise RewardChunkError(f"{REWARD_FN}() may not use **kwargs")
            pairs.append((kw.arg, kw.value))
    elif isinstance(value, ast.Dict):
        for k, v in zip(value.keys, value.values):
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                raise RewardChunkError(f"{REWARD_FN}() keys must be string literals")
            pairs.append((k.value, v))
    else:
        raise RewardChunkError(f"{REWARD_FN}() must return dict(...) or a {{...}} literal")
    weights: dict[str, float] = {}
    for key, node in pairs:
        if not NAME_RE.match(key):
            raise RewardChunkError(f"component name {key!r} must match {NAME_RE.pattern}")
        if key in weights:
            raise RewardChunkError(f"component {key!r} is weighted twice")
        weights[key] = _number(node, key)
    if not weights:
        raise RewardChunkError(f"{REWARD_FN}() returns no weights")
    return weights


# --------------------------------------------------------------------------- #
# Writing the chunk back
# --------------------------------------------------------------------------- #
def format_weight(value: float) -> str:
    """Stable text of a weight: 4 significant digits, always a float literal."""
    return repr(float(f"{float(value):.{SIGNIFICANT_DIGITS}g}"))


def _round(value: float) -> float:
    return min(MAX_WEIGHT, max(0.0, float(format_weight(value))))


def render_function(weights: dict[str, float]) -> str:
    """Canonical source of get_reward_kwargs() for these weights."""
    if any(keyword.iskeyword(k) for k in weights):
        # dict(name=...) cannot spell a keyword; a literal can.
        body = "".join(f"        {json.dumps(k)}: {format_weight(v)},\n" for k, v in weights.items())
        return f"def {REWARD_FN}():\n    return {{\n{body}    }}\n"
    body = "".join(f"        {k}={format_weight(v)},\n" for k, v in weights.items())
    return f"def {REWARD_FN}():\n    return dict(\n{body}    )\n"


def render_weights(chunk: str, weights: dict[str, float]) -> str:
    """``chunk`` with only its get_reward_kwargs() definition rewritten."""
    fn = _reward_function(chunk)
    lines = chunk.splitlines(keepends=True)
    new = render_function(weights).splitlines(keepends=True)
    out = "".join(lines[:fn.lineno - 1] + new + lines[fn.end_lineno:])
    if parse_weights(out) != {k: _round(v) for k, v in weights.items()}:
        raise RewardChunkError("rendered reward chunk does not read back")  # never expected
    return out


# --------------------------------------------------------------------------- #
# Variation operators
# --------------------------------------------------------------------------- #
def rng_for(key: str) -> tuple[np.random.Generator, str]:
    """Generator seeded by sha256 of ``key``'s basename (the child file, so its
    gene id), and that seed in hex."""
    digest = hashlib.sha256(os.path.basename(str(key)).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed), f"{seed:016x}"


def mutate_weights(weights: dict[str, float], sigma: float,
                   rng: np.random.Generator) -> dict[str, float]:
    """Mutated copy of ``weights`` (scheme in the module docstring)."""
    if not (math.isfinite(sigma) and sigma >= 0):
        raise RewardChunkError(f"mutation sigma must be a finite number >= 0, got {sigma!r}")
    names = list(weights)
    w = np.array([weights[n] for n in names], dtype=float)
    if sigma == 0:
        return dict(weights)
    scale = float(w.mean()) if w.sum() > 0 else 1.0
    before = [_round(v) for v in w]
    for _ in range(_MAX_REDRAWS):
        z = rng.standard_normal(len(w))
        e = rng.standard_normal(len(w))
        new = np.clip(w * np.exp(sigma * z) + ADDITIVE_FRACTION * sigma * scale * e, 0.0, MAX_WEIGHT)
        child = [_round(v) for v in new]
        if child != before:
            return dict(zip(names, child))
    raise RewardChunkError(f"{_MAX_REDRAWS} mutation draws all left the weights unchanged")


def crossover_weights(wx: dict[str, float], wy: dict[str, float],
                      rng: np.random.Generator) -> tuple[dict[str, float], list[str]]:
    """Uniform crossover; returns the child (in x's key order) and the keys taken from y."""
    if set(wx) != set(wy):
        raise RewardChunkError(f"parents weight different components: {sorted(wx)} vs {sorted(wy)}")
    names = list(wx)
    from_y = [n for n, take_y in zip(names, rng.random(len(names)) < 0.5) if take_y]
    differing = [n for n in names if _round(wx[n]) != _round(wy[n])]
    if differing and not any(n in from_y for n in differing):
        from_y.append(differing[int(rng.integers(len(differing)))])
    child = {n: _round(wy[n] if n in from_y else wx[n]) for n in names}
    return child, [n for n in names if n in from_y]


def log_block(title: str, line: str) -> str:
    """Comment block for the top of a child file (the GeneCrossed convention).

    One line of detail: descendants inherit the header, and crossover copies
    the other parent's header into the child too.
    """
    return f"# {'=' * 10} Start: {title}\n# {line}\n# {'=' * 10} End:\n"


def mutate_reward_parts(parts: list[str], idx: int, sigma: float, key: str) -> list[str]:
    """Gene chunks with chunk ``idx``'s weights mutated and the change logged in the header."""
    old = parse_weights(parts[idx])
    rng, seed = rng_for(key)
    new = mutate_weights(old, sigma, rng)
    out = list(parts)
    out[idx] = render_weights(parts[idx], new)
    changes = ", ".join(f"{n} {format_weight(old[n])}->{format_weight(new[n])}" for n in old)
    out[0] = log_block("RewardWeightsMutated",
                       f"src/aux_weights.py, no LLM; sigma={sigma:g}, rng seed {seed}: {changes}") + out[0]
    return out


def crossover_reward_parts(parts_x: list[str], parts_y: list[str], idx: int, key: str) -> list[str]:
    """x's chunks with chunk ``idx``'s weights crossed with y's, logged in the header."""
    if not (is_reward_chunk(parts_x[idx]) and is_reward_chunk(parts_y[idx])):
        raise RewardChunkError(f"chunk {idx} is a reward chunk in only one parent")
    wx, wy = parse_weights(parts_x[idx]), parse_weights(parts_y[idx])
    rng, seed = rng_for(key)
    child, from_y = crossover_weights(wx, wy, rng)
    out = list(parts_x)
    out[idx] = render_weights(parts_x[idx], child)
    picks = ", ".join(f"{n} {format_weight(child[n])}({'y' if n in from_y else 'x'})" for n in wx)
    out[0] = log_block("RewardWeightsCrossed",
                       f"src/aux_weights.py, no LLM; uniform, rng seed {seed}: {picks}") + out[0]
    return out


# --------------------------------------------------------------------------- #
# Library and seed gene
# --------------------------------------------------------------------------- #
def library_names(path: str) -> list[str]:
    """Component names of a library JSON, structurally checked (no code is run)."""
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError) as exc:
        raise RewardChunkError(f"cannot read aux library {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != LIBRARY_SCHEMA:
        raise RewardChunkError(f"{path}: schema {payload.get('schema') if isinstance(payload, dict) else None!r}"
                               f", expected {LIBRARY_SCHEMA!r}")
    comps = payload.get("components")
    if not isinstance(comps, list) or not comps or len(comps) > MAX_COMPONENTS:
        raise RewardChunkError(f"{path}: needs 1-{MAX_COMPONENTS} components")
    names = [c.get("name") if isinstance(c, dict) else None for c in comps]
    for name in names:
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise RewardChunkError(f"{path}: component name {name!r} must match {NAME_RE.pattern}")
    if len(set(names)) != len(names):
        raise RewardChunkError(f"{path}: duplicate component names {names}")
    return names


def seed_weights(names: list[str], total: float) -> dict[str, float]:
    """``total`` split equally over the components, in library order."""
    if not (math.isfinite(total) and total > 0):
        raise RewardChunkError(f"initial weight total must be > 0, got {total!r}")
    each = total / len(names)
    if each > MAX_WEIGHT:
        raise RewardChunkError(f"total {total:g} over {len(names)} components gives {each:g} each, "
                               f"above MAX_WEIGHT {MAX_WEIGHT:g}")
    return {n: _round(each) for n in names}


def check_seed_gene(seed_path: str, library_path: str, total: float | None = None) -> dict[str, float]:
    """Weights of a multi-aux seed gene, checked against the run's library.

    Every gene descends from the seed and keeps its keys, so a seed built
    for another library would make every evaluation fail; this catches it
    before any job is submitted. With ``total`` (LLMGE_AUX_INIT_TOTAL) the
    seed's weights must also add up to it (up to the 4-digit rounding), so
    the run's stated starting point is the one it uses.
    """
    with open(seed_path, encoding="utf-8") as fh:
        text = fh.read()
    try:
        weights = check_seed_gene_text(text, library_names(library_path))
        if total is not None and not math.isclose(sum(weights.values()), total, rel_tol=1e-3):
            raise RewardChunkError(f"weights add up to {sum(weights.values()):g}, but "
                                   f"LLMGE_AUX_INIT_TOTAL is {total:g}")
        return weights
    except RewardChunkError as exc:
        raise RewardChunkError(f"seed gene {seed_path}, library {library_path}: {exc}") from exc


def check_seed_gene_text(text: str, names: list[str]) -> dict[str, float]:
    """check_seed_gene on the gene's text and the library's component names."""
    parts = split_gene(text)
    reward = [i for i in range(1, len(parts)) if is_reward_chunk(parts[i])]
    if len(reward) != 1:
        raise RewardChunkError(f"expected exactly one {REWARD_FN}() chunk, found {len(reward)} "
                               "(build the seed with src/make_multiaux_seed.py)")
    weights = parse_weights(parts[reward[0]])
    if set(weights) != set(names):
        raise RewardChunkError(f"gene weights {list(weights)} but the library has {names}; "
                               "rebuild the seed with src/make_multiaux_seed.py")
    return weights
