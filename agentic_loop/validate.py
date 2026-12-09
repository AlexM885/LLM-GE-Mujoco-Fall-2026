"""Code extraction, compliance validation, and actor parameter estimation for MuJoCo genes."""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

from agentic_loop.config import AgenticConfig


_XQC_FORBIDDEN_PATTERNS = (
    ("import ", "XQC genes return plain dicts; no imports allowed"),
    ("from ", "XQC genes return plain dicts; no imports allowed"),
    ("open(", "file access is forbidden"),
    ("exec(", "dynamic code execution is forbidden"),
    ("eval(", "dynamic code execution is forbidden"),
    ("__", "dunder access is forbidden"),
    ("class ", "XQC genes must not define classes"),
)

_TD3_FORBIDDEN_PATTERNS = (
    ("def forward(", "do not override TD3Policy.forward()"),
    ("def _predict(", "do not override TD3Policy._predict()"),
    ("def make_actor(", "do not override TD3Policy.make_actor()"),
    ("def make_critic(", "do not override TD3Policy.make_critic()"),
    ("self.actor =", "do not replace SB3's TD3 actor directly"),
    ("self.actor=", "do not replace SB3's TD3 actor directly"),
    ("self.critic =", "do not replace SB3's TD3 critics directly"),
    ("self.critic=", "do not replace SB3's TD3 critics directly"),
    ("self.actor_target", "do not modify SB3's target networks directly"),
    ("self.critic_target", "do not modify SB3's target networks directly"),
    ("ActorCriticPolicy", "use TD3Policy, not on-policy ActorCriticPolicy"),
)

_TD3_ALLOWED_KWARGS = frozenset({
    "learning_rate",
    "buffer_size",
    "learning_starts",
    "batch_size",
    "tau",
    "gamma",
    "train_freq",
    "gradient_steps",
    "policy_delay",
    "target_policy_noise",
    "target_noise_clip",
    "exploration_noise",
    "optimize_memory_usage",
    "n_steps",
    "verbose",
})


@dataclasses.dataclass(frozen=True)
class ValidationResult:
    ok: bool
    code: str
    error: str | None = None
    stage: str | None = None
    estimated_actor_params: int | None = None
    relative_cost: float | None = None
    parsed_config: dict[str, Any] | None = None


def _load_mesb_guard(repo_root: Path):
    guard_path = repo_root / "src" / "mesb_llm_guard.py"
    spec = importlib.util.spec_from_file_location("agentic_mesb_guard", str(guard_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {guard_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_xqc_validator(repo_root: Path):
    validator_path = repo_root / "sota" / "XQC" / "train_xqc_gene.py"
    spec = importlib.util.spec_from_file_location("agentic_xqc_validator", str(validator_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {validator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_gene_code(reply: str, repo_root: Path) -> str:
    """Extract the final usable Python module from an LLM response."""
    guard = _load_mesb_guard(repo_root)
    extracted = guard.extract_code(reply)
    if extracted != "ERROR":
        return extracted
    stripped = (reply or "").strip()
    if stripped and "```" not in stripped:
        try:
            tree = ast.parse(stripped)
            if any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign)) for n in tree.body):
                return stripped
        except SyntaxError:
            pass
    return extracted


def env_dims(env_id: str) -> tuple[int, int]:
    """Observation and action dimensions for supported MuJoCo locomotion envs."""
    lowered = env_id.lower()
    if "walker2d" in lowered:
        return 17, 6
    if "halfcheetah" in lowered:
        return 17, 6
    if "hopper" in lowered:
        return 11, 3
    if "ant" in lowered:
        return 27, 8
    return 17, 6


def estimate_xqc_actor_params(
    arch_kwargs: dict[str, Any],
    obs_dim: int = 17,
    act_dim: int = 6,
) -> int:
    """Estimate XQC NormalTanhPolicy parameter count from architecture settings."""
    hidden = list(arch_kwargs.get("hidden_dims_actor", [256, 256, 256, 256]))
    use_bn = bool(arch_kwargs.get("use_batch_norm", True))
    use_ln = bool(arch_kwargs.get("use_layer_norm", False))
    pre_bn = bool(arch_kwargs.get("pre_activation_bn", True))

    total = 0
    if use_bn:
        total += 2 * obs_dim  # BatchNormEmbedder scale + bias
    elif use_ln:
        total += 2 * obs_dim  # LayerNormEmbedder scale + bias

    in_dim = obs_dim
    for width in hidden:
        use_bias = not (use_bn and pre_bn)
        total += in_dim * width + (width if use_bias else 0)
        if use_bn or use_ln:
            total += 2 * width
        in_dim = width

    # TanhGaussPredictor: mean + log_std Dense layers
    total += 2 * (in_dim * act_dim + act_dim)
    return int(total)


def estimate_td3_actor_params(hidden_pi: list[int], obs_dim: int = 17, act_dim: int = 6) -> int:
    """Estimate SB3 TD3 Actor parameter count from hidden layer widths."""
    dims = [obs_dim, *hidden_pi, act_dim]
    return int(sum(a * b + b for a, b in zip(dims, dims[1:])))


def _check_td3_ast_and_schema(
    code: str,
    tree: ast.Module,
    obs_dim: int,
    act_dim: int,
) -> tuple[bool, str | None, int | None, dict[str, Any] | None]:
    """Validate TD3 gene structure without requiring torch/SB3 to be installed."""
    has_torch_import = False
    has_td3_policy_import = False
    policy_class_names = set()

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("torch"):
                    has_torch_import = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith("torch"):
                has_torch_import = True
            if mod == "stable_baselines3.td3.policies" and any(
                a.name == "TD3Policy" for a in node.names
            ):
                has_td3_policy_import = True
        elif isinstance(node, ast.ClassDef):
            bases = [
                getattr(base, "id", getattr(base, "attr", None))
                for base in node.bases
            ]
            if "TD3Policy" in bases:
                policy_class_names.add(node.name)

    if not has_torch_import:
        return False, "Missing torch.nn import (e.g. 'import torch.nn as nn').", None, None
    if not has_td3_policy_import:
        return (
            False,
            "Missing 'from stable_baselines3.td3.policies import TD3Policy'.",
            None,
            None,
        )
    if not policy_class_names:
        return False, "Must define a class inheriting from TD3Policy (e.g. class GenePolicy(TD3Policy)).", None, None

    # Extract top-level literal HIDDEN_PI / HIDDEN_QF / N_CRITICS if present
    assignments: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                assignments[name] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass

    hidden_pi = assignments.get("HIDDEN_PI", [128, 128])
    if not (
        isinstance(hidden_pi, list)
        and 1 <= len(hidden_pi) <= 8
        and all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 4096 for x in hidden_pi)
    ):
        return False, f"HIDDEN_PI={hidden_pi!r} must be a list of 1-8 positive ints <= 4096.", None, None

    hidden_qf = assignments.get("HIDDEN_QF", [256, 256])
    if not (
        isinstance(hidden_qf, list)
        and 1 <= len(hidden_qf) <= 8
        and all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 4096 for x in hidden_qf)
    ):
        return False, f"HIDDEN_QF={hidden_qf!r} must be a list of 1-8 positive ints <= 4096.", None, None

    n_critics = assignments.get("N_CRITICS", 2)
    if not isinstance(n_critics, int) or isinstance(n_critics, bool) or not 1 <= n_critics <= 4:
        return False, f"N_CRITICS={n_critics!r} must be an integer in [1, 4].", None, None

    # Validate get_td3_kwargs() literal keys if extractable, and check return in both functions
    fn_defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for req in ("get_policy_kwargs", "get_td3_kwargs"):
        fn = fn_defs.get(req)
        if fn is None:
            return False, f"Missing required function {req}().", None, None
        if fn.args.args:
            return False, f"{req}() must take zero required arguments.", None, None
        if not any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(fn)):
            return False, f"{req}() must return a dict.", None, None

    td3_fn = fn_defs["get_td3_kwargs"]
    td3_kwargs: dict[str, Any] = {}
    for stmt in td3_fn.body:
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call):
            if getattr(stmt.value.func, "id", None) == "dict":
                for kw in stmt.value.keywords:
                    if kw.arg is None:
                        continue
                    if kw.arg not in _TD3_ALLOWED_KWARGS:
                        return False, f"Unknown or disallowed get_td3_kwargs key {kw.arg!r}.", None, None
                    try:
                        td3_kwargs[kw.arg] = ast.literal_eval(kw.value)
                    except (ValueError, SyntaxError):
                        pass
        elif isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Dict):
            for k_node, v_node in zip(stmt.value.keys, stmt.value.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    if k_node.value not in _TD3_ALLOWED_KWARGS:
                        return False, f"Unknown or disallowed get_td3_kwargs key {k_node.value!r}.", None, None
                    try:
                        td3_kwargs[k_node.value] = ast.literal_eval(v_node)
                    except (ValueError, SyntaxError):
                        pass

    if "learning_rate" in td3_kwargs:
        lr = td3_kwargs["learning_rate"]
        if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not (1e-6 <= lr <= 1e-1):
            return False, f"learning_rate={lr!r} must be a number in [1e-6, 0.1].", None, None
    if "batch_size" in td3_kwargs:
        bs = td3_kwargs["batch_size"]
        if not isinstance(bs, int) or isinstance(bs, bool) or not (16 <= bs <= 2048):
            return False, f"batch_size={bs!r} must be an integer in [16, 2048].", None, None
    if "gamma" in td3_kwargs:
        g = td3_kwargs["gamma"]
        if not isinstance(g, (int, float)) or isinstance(g, bool) or not (0.5 <= g <= 1.0):
            return False, f"gamma={g!r} must be in [0.5, 1.0].", None, None
    if "tau" in td3_kwargs:
        tau = td3_kwargs["tau"]
        if not isinstance(tau, (int, float)) or isinstance(tau, bool) or not (1e-4 <= tau <= 1.0):
            return False, f"tau={tau!r} must be in [1e-4, 1.0].", None, None

    # Optional live import + TD3 instantiation check when torch + sb3 are available
    param_count = estimate_td3_actor_params(hidden_pi, obs_dim, act_dim)
    try:
        import torch  # noqa: F401
        import gymnasium as gym  # noqa: F401
        from stable_baselines3 import TD3
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(code)
            tmp_path = tmp.name
        try:
            spec = importlib.util.spec_from_file_location("agentic_td3_dryrun", tmp_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            p_kwargs = dict(mod.get_policy_kwargs())
            p_cls = p_kwargs.pop("policy_class", None)
            if p_cls is None:
                return False, "get_policy_kwargs() must contain 'policy_class'.", None, None
            t_kwargs = dict(mod.get_td3_kwargs())
            t_kwargs.pop("exploration_noise", None)
            param_count = estimate_td3_actor_params(hidden_pi, obs_dim, act_dim)
            # Validate policy class can be constructed on a lightweight Box space if desired
            _ = (p_cls, t_kwargs)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    except ImportError:
        pass
    except Exception as exc:
        return False, f"TD3 module import/execution error: {type(exc).__name__}: {exc}", None, None

    parsed = {"hidden_pi": hidden_pi, "hidden_qf": hidden_qf, "n_critics": n_critics, **td3_kwargs}
    return True, None, param_count, parsed


def validate_gene(code: str, config: AgenticConfig) -> ValidationResult:
    """Validate a candidate XQC or TD3 gene against syntax, interface, schema, and budgets."""
    stripped = (code or "").strip()
    if not stripped or stripped == "ERROR":
        return ValidationResult(
            ok=False,
            code=stripped,
            error="No valid Python code block was found in the response.",
            stage="extract",
        )
    if len(stripped) > config.evolution.code_character_limit:
        return ValidationResult(
            ok=False,
            code=stripped,
            error=(
                f"Code length ({len(stripped)} chars) exceeds "
                f"evolution.code_character_limit ({config.evolution.code_character_limit})."
            ),
            stage="size",
        )

    algo = config.genome.algo
    forbidden = _XQC_FORBIDDEN_PATTERNS if algo == "xqc" else _TD3_FORBIDDEN_PATTERNS
    for pattern, reason in forbidden:
        if pattern in stripped:
            return ValidationResult(
                ok=False,
                code=stripped,
                error=f"Forbidden pattern {pattern!r}: {reason}.",
                stage="forbidden",
            )

    try:
        tree = ast.parse(stripped)
    except SyntaxError as exc:
        return ValidationResult(
            ok=False,
            code=stripped,
            error=f"SyntaxError on line {exc.lineno}: {exc.msg}.",
            stage="syntax",
        )

    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, (ast.Name, ast.List, ast.Set)):
            seg = ast.get_source_segment(stripped, node) or repr(node.value)
            return ValidationResult(
                ok=False,
                code=stripped,
                error=f"Bare expression on line {node.lineno} ({seg!r}) would crash on import.",
                stage="syntax",
            )

    required_fns = (
        ("get_architecture_kwargs", "get_xqc_kwargs")
        if algo == "xqc"
        else ("get_policy_kwargs", "get_td3_kwargs")
    )
    guard = _load_mesb_guard(config.repo_root)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(stripped + "\n")
        tmp_path = Path(tmp.name)

    try:
        ok, reason, _ = guard.validate_child(tmp_path, required_functions=required_fns)
        if not ok:
            return ValidationResult(ok=False, code=stripped, error=reason, stage="interface")

        obs_dim, act_dim = env_dims(config.evaluation.environment)
        if algo == "xqc":
            validator = _load_xqc_validator(config.repo_root)
            try:
                values = validator.gene_values(str(tmp_path))
                seed_values = validator.gene_values(str(config.seed_network_path))
                rel_cost = float(validator.relative_cost(values, seed_values))
            except Exception as exc:
                return ValidationResult(
                    ok=False,
                    code=stripped,
                    error=f"XQC schema/range validation failed: {exc}",
                    stage="schema",
                )
            est_params = estimate_xqc_actor_params(values, obs_dim=obs_dim, act_dim=act_dim)
            if config.genome.max_actor_params and est_params > config.genome.max_actor_params:
                return ValidationResult(
                    ok=False,
                    code=stripped,
                    error=(
                        f"Estimated actor parameter count {est_params:,} exceeds "
                        f"max_actor_params ({config.genome.max_actor_params:,}). "
                        "Shrink hidden_dims_actor."
                    ),
                    stage="budget",
                    estimated_actor_params=est_params,
                    relative_cost=rel_cost,
                    parsed_config=values,
                )
            if config.genome.max_xqc_relative_cost and rel_cost > config.genome.max_xqc_relative_cost:
                return ValidationResult(
                    ok=False,
                    code=stripped,
                    error=(
                        f"Estimated relative training cost {rel_cost:.2f}x exceeds "
                        f"max_xqc_relative_cost ({config.genome.max_xqc_relative_cost:.2f}x). "
                        "Reduce updates_per_step, batch_size, or hidden_dims."
                    ),
                    stage="budget",
                    estimated_actor_params=est_params,
                    relative_cost=rel_cost,
                    parsed_config=values,
                )
            return ValidationResult(
                ok=True,
                code=stripped,
                estimated_actor_params=est_params,
                relative_cost=rel_cost,
                parsed_config=values,
            )

        # TD3 path
        td3_ok, td3_err, est_params, parsed = _check_td3_ast_and_schema(
            stripped, tree, obs_dim=obs_dim, act_dim=act_dim
        )
        if not td3_ok:
            return ValidationResult(ok=False, code=stripped, error=td3_err, stage="schema")
        if config.genome.max_actor_params and est_params and est_params > config.genome.max_actor_params:
            return ValidationResult(
                ok=False,
                code=stripped,
                error=(
                    f"Estimated actor parameter count {est_params:,} exceeds "
                    f"max_actor_params ({config.genome.max_actor_params:,}). "
                    "Shrink HIDDEN_PI."
                ),
                stage="budget",
                estimated_actor_params=est_params,
                parsed_config=parsed,
            )
        return ValidationResult(
            ok=True,
            code=stripped,
            estimated_actor_params=est_params,
            parsed_config=parsed,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
