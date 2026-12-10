"""Evaluate compliant XQC and TD3 neural-network genes via Slurm (--wait), local subprocess, or mock."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from agentic_loop.config import AgenticConfig
from agentic_loop.validate import ValidationResult

_RESULTS_IO_LOCK = threading.Lock()


def _load_results_io(repo_root: Path):
    """Load and cache sota/MujocoRL/results_io.py safely across worker threads."""
    module_name = "agentic_results_io"
    with _RESULTS_IO_LOCK:
        cached = sys.modules.get(module_name)
        if cached is not None:
            return cached
        repo_str = str(repo_root)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        path = repo_root / "sota" / "MujocoRL" / "results_io.py"
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load {path}")
        module = importlib.util.module_from_spec(spec)
        # Register before exec_module so @dataclass with future annotations resolves __module__.
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        return module


def _first_job_id(text: str | None) -> str | None:
    for line in (text or "").splitlines():
        token = line.strip().split(";")[0]
        if token.isdigit():
            return token
    return None


def _tail(path: Path, n: int = 30) -> str:
    try:
        return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-n:])
    except OSError:
        return ""


def _tail_slurm_logs(slurm_logs_dir: Path, candidate_id: str, n: int = 30) -> str:
    """Collect recent lines from matching Slurm .out and .err logs for a gene."""
    chunks = []
    for ext in ("err", "out"):
        matches = sorted(slurm_logs_dir.glob(f"eval_{candidate_id}-*.{ext}"))
        if matches:
            text = _tail(matches[-1], n=n)
            if text.strip():
                chunks.append(f"[{matches[-1].name}]\n{text}")
    return "\n".join(chunks)


def _trainer_args(
    config: AgenticConfig,
    gene_id: str,
    gene_file: Path,
    out_json: Path,
    model_dir: Path,
    generation: int,
    train_seed: int,
) -> list[str]:
    ev = config.evaluation
    repo = config.repo_root
    if config.genome.algo == "xqc":
        script = repo / "sota" / "MujocoRL" / "train_gene_xqc.py"
        return [
            str(script),
            "--gene-file", str(gene_file),
            "--gene-id", gene_id,
            "--out-json", str(out_json),
            "--run-dir", str(model_dir / gene_id),
            "--generation", str(generation),
            "--env", ev.environment,
            "--seed", str(ev.xqc_seed),
            "--timesteps", str(ev.timesteps),
            "--num-seeds", str(ev.num_seeds),
            "--eval-episodes", str(ev.eval_episodes),
            "--max-steps", str(ev.eval_max_steps),
        ]
    script = repo / "sota" / "MujocoRL" / "train_gene.py"
    return [
        str(script),
        "--gene-file", str(gene_file),
        "--gene-id", gene_id,
        "--out-json", str(out_json),
        "--model-dir", str(model_dir),
        "--generation", str(generation),
        "--env", ev.environment,
        "--seed", str(train_seed),
        "--eval-seed", str(ev.eval_seed),
        "--timesteps", str(ev.timesteps),
        "--eval-episodes", str(ev.eval_episodes),
        "--eval-max-steps", str(ev.eval_max_steps),
        "--device", ev.device,
    ]


def _mock_evaluate(
    candidate_id: str,
    code: str,
    validation: ValidationResult,
    config: AgenticConfig,
    out_json: Path,
) -> dict[str, Any]:
    """Deterministic offline evaluation for tests & smoke runs without MuJoCo/GPU."""
    if "# MOCK_FAIL_RUNTIME" in code:
        return {
            "valid": False,
            "stage": "train",
            "error": "Simulated runtime training failure (# MOCK_FAIL_RUNTIME).",
            "log_tail": "ValueError: simulated divergence during training",
            "simulator_steps": config.evaluation.timesteps * config.evaluation.num_seeds,
            "param_count": validation.estimated_actor_params,
            "train_time_sec": 0.1,
        }

    params = validation.estimated_actor_params or 10000
    digest = int(hashlib.sha256(code.encode("utf-8")).hexdigest()[:8], 16)
    jitter = (digest % 1000) / 1000.0
    # Reward realistic tradeoff: reasonable hidden widths score well; tiny or huge nets vary
    size_bonus = max(0.0, 2000.0 - abs(params - 40_000) / 150.0)
    mean_reward = round(1500.0 + size_bonus + 800.0 * jitter, 2)
    mean_distance = round(mean_reward * 0.08, 2)
    foot0 = round(0.2 + 0.6 * ((digest % 97) / 97.0), 4)
    foot1 = round(0.2 + 0.6 * (((digest // 97) % 97) / 97.0), 4)
    payload = {
        "schema_version": 1,
        "gene_id": candidate_id,
        "status": "success",
        "env_id": config.evaluation.environment,
        "algorithm": config.genome.algo.upper(),
        "timesteps": config.evaluation.timesteps,
        "num_train_seeds": config.evaluation.num_seeds,
        "mean_reward": mean_reward,
        "std_reward": round(50.0 + 40.0 * jitter, 2),
        "param_count": int(params),
        "train_time_sec": 0.05,
        "behavior": {
            "foot_contact_0": foot0,
            "foot_contact_1": foot1,
            "mean_distance": mean_distance,
            "mean_control_cost": 12.5,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "valid": True,
        "mean_reward": mean_reward,
        "std_reward": payload["std_reward"],
        "mean_distance": mean_distance,
        "mean_return_forward": mean_reward,
        "mean_control_cost": 12.5,
        "foot_contact_0": foot0,
        "foot_contact_1": foot1,
        "param_count": int(params),
        "relative_cost": validation.relative_cost,
        "train_time_sec": 0.05,
        "simulator_steps": config.evaluation.timesteps * config.evaluation.num_seeds,
    }


def _outcome_to_dict(
    outcome,
    validation: ValidationResult,
    config: AgenticConfig,
    log_file: Path,
    slurm_logs_dir: Path | None = None,
    candidate_id: str = "",
) -> dict[str, Any]:
    steps = config.evaluation.timesteps * config.evaluation.num_seeds
    if not outcome.ok:
        payload = outcome.payload or {}
        tail = payload.get("log_tail") or _tail(log_file)
        if not tail and slurm_logs_dir and candidate_id:
            tail = _tail_slurm_logs(slurm_logs_dir, candidate_id)
        return {
            "valid": False,
            "stage": payload.get("stage", "evaluate"),
            "error": outcome.reason or payload.get("error") or "Evaluation failed.",
            "log_tail": tail,
            "param_count": payload.get("param_count") or validation.estimated_actor_params,
            "train_time_sec": payload.get("train_time_sec", 0.0),
            "simulator_steps": steps,
        }
    p = outcome.payload
    b = p.get("behavior", {})
    return {
        "valid": True,
        "mean_reward": float(p["mean_reward"]),
        "std_reward": float(p.get("std_reward", 0.0)),
        "mean_distance": float(b.get("mean_distance", 0.0)),
        "mean_return_forward": float(b.get("mean_return_forward", p["mean_reward"])),
        "mean_control_cost": float(b.get("mean_control_cost", 0.0)),
        "foot_contact_0": float(b.get("foot_contact_0", 0.0)),
        "foot_contact_1": float(b.get("foot_contact_1", 0.0)),
        "param_count": int(p.get("param_count") or validation.estimated_actor_params or 0),
        "relative_cost": validation.relative_cost,
        "train_time_sec": float(p.get("train_time_sec", 0.0)),
        "simulator_steps": steps,
    }


def evaluate_gene(
    candidate_id: str,
    code: str,
    validation: ValidationResult,
    config: AgenticConfig,
    run_directory: Path,
    generation: int,
    train_seed: int,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Train and evaluate a compliant neural-network gene and return structured metrics."""
    ev = config.evaluation
    genes_dir = run_directory / "genes"
    evals_dir = run_directory / "evals"
    logs_dir = run_directory / "logs"
    slurm_logs_dir = run_directory / "slurm_logs"
    models_dir = run_directory / "models"
    for directory in (genes_dir, evals_dir, logs_dir, slurm_logs_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    gene_file = genes_dir / f"{candidate_id}.py"
    gene_file.write_text(code + "\n", encoding="utf-8")
    out_json = evals_dir / f"{candidate_id}.json"
    log_file = logs_dir / f"{candidate_id}.log"

    if ev.mode == "mock":
        return _mock_evaluate(candidate_id, code, validation, config, out_json)

    timeout = (
        ev.timeout_seconds
        if timeout_seconds is None
        else min(ev.timeout_seconds, timeout_seconds)
    )
    if timeout <= 0:
        return {
            "valid": False,
            "stage": "timeout",
            "error": "No wall-clock budget remains for evaluation.",
            "simulator_steps": 0,
        }

    # Remove stale output if this candidate ID is being re-evaluated after repair
    out_json.unlink(missing_ok=True)

    args = _trainer_args(
        config,
        gene_id=candidate_id,
        gene_file=gene_file,
        out_json=out_json,
        model_dir=models_dir,
        generation=generation,
        train_seed=train_seed,
    )

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if config.genome.algo == "xqc":
        env["LLMGE_XQC_EVAL_INTERVAL"] = str(ev.xqc_eval_interval)
        if config.genome.max_xqc_relative_cost:
            env["LLMGE_XQC_COST_CAP"] = str(config.genome.max_xqc_relative_cost)

    if ev.mode == "slurm":
        script_rel = (
            ev.slurm_eval_script_xqc
            if config.genome.algo == "xqc"
            else ev.slurm_eval_script_td3
        )
        slurm_script = config.repo_root / script_rel
        slurm_env = dict(env)
        slurm_env.pop("CUDA_VISIBLE_DEVICES", None)
        slurm_out = slurm_logs_dir / f"eval_{candidate_id}-%j.out"
        slurm_err = slurm_logs_dir / f"eval_{candidate_id}-%j.err"
        cmd = [
            "sbatch",
            "--wait",
            "--parsable",
            "--job-name", f"ag-{candidate_id[:12]}",
            "--output", str(slurm_out),
            "--error", str(slurm_err),
            *shlex.split(ev.slurm_eval_flags),
            str(slurm_script),
            *args[1:],
        ]
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(config.repo_root),
                env=slurm_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                out, err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate()
                job_id = _first_job_id(out)
                if job_id:
                    subprocess.run(["scancel", job_id], check=False)
                out_json.unlink(missing_ok=True)
                return {
                    "valid": False,
                    "stage": "slurm_timeout",
                    "error": f"Slurm job {job_id or '?'} exceeded {timeout:.0f}s.",
                    "log_tail": _tail_slurm_logs(slurm_logs_dir, candidate_id),
                    "param_count": validation.estimated_actor_params,
                    "train_time_sec": time.monotonic() - started,
                    "simulator_steps": ev.timesteps * ev.num_seeds,
                }
            if not out_json.exists():
                job_id = _first_job_id(out)
                if job_id:
                    subprocess.run(["scancel", job_id], check=False)
                return {
                    "valid": False,
                    "stage": "slurm",
                    "error": (
                        f"Slurm job {job_id or '?'} exited ({proc.returncode}) without result JSON"
                        + (f": {err.strip()[-300:]}" if err.strip() else "")
                    ),
                    "log_tail": _tail_slurm_logs(slurm_logs_dir, candidate_id),
                    "param_count": validation.estimated_actor_params,
                    "train_time_sec": time.monotonic() - started,
                    "simulator_steps": ev.timesteps * ev.num_seeds,
                }
        except OSError as exc:
            return {
                "valid": False,
                "stage": "slurm",
                "error": f"Could not execute sbatch: {exc}",
                "param_count": validation.estimated_actor_params,
                "simulator_steps": 0,
            }
    else:
        # Local subprocess evaluation
        started = time.monotonic()
        if ev.python_cmd.strip():
            cmd = [*shlex.split(ev.python_cmd), *args]
        elif config.genome.algo == "xqc":
            env_sh = config.repo_root / "sota" / "XQC" / "pace" / "env.sh"
            quoted_args = " ".join(shlex.quote(a) for a in args)
            cmd = [
                "bash",
                "-lc",
                f"export XQC_REPO={shlex.quote(str(config.repo_root))} && "
                f"source {shlex.quote(str(env_sh))} && python {quoted_args}",
            ]
        else:
            eval_proj = config.repo_root / "sota" / "MujocoRL" / "eval_env"
            cmd = [
                "env", "-u", "VIRTUAL_ENV", "uv", "run",
                "--project", str(eval_proj), "python", *args,
            ]

        try:
            with open(log_file, "w", encoding="utf-8") as log_fh:
                proc = subprocess.run(
                    cmd,
                    cwd=str(config.repo_root),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                )
        except subprocess.TimeoutExpired:
            out_json.unlink(missing_ok=True)
            return {
                "valid": False,
                "stage": "timeout",
                "error": f"Local evaluation exceeded {timeout:.0f}s.",
                "log_tail": _tail(log_file),
                "param_count": validation.estimated_actor_params,
                "train_time_sec": time.monotonic() - started,
                "simulator_steps": ev.timesteps * ev.num_seeds,
            }
        except OSError as exc:
            return {
                "valid": False,
                "stage": "subprocess",
                "error": f"Could not launch evaluation process: {exc}",
                "param_count": validation.estimated_actor_params,
                "simulator_steps": 0,
            }
        if proc.returncode != 0 and not out_json.exists():
            return {
                "valid": False,
                "stage": "subprocess",
                "error": f"Evaluation exited with code {proc.returncode}.",
                "log_tail": _tail(log_file),
                "param_count": validation.estimated_actor_params,
                "train_time_sec": time.monotonic() - started,
                "simulator_steps": ev.timesteps * ev.num_seeds,
            }

    results_io = _load_results_io(config.repo_root)
    outcome = results_io.read_outcome(out_json, candidate_id)
    return _outcome_to_dict(
        outcome,
        validation,
        config,
        log_file,
        slurm_logs_dir=slurm_logs_dir,
        candidate_id=candidate_id,
    )
