"""Load, validate, and emit the single-source experiment configuration."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from collections.abc import Mapping as ABCMapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_args, get_origin

import yaml


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


@dataclasses.dataclass(frozen=True)
class PathsConfig:
    repo_root: str
    results_directory: str
    run_directory: str
    scratch_directory: str
    hostname_file: str
    resume_directory: str


@dataclasses.dataclass(frozen=True)
class LLMConfig:
    backend: str
    server_host: str
    server_port: int
    generate_endpoint: str
    health_endpoint: str
    request_timeout_seconds: float
    retries: int
    retry_backoff_seconds: float
    max_concurrent_requests: int
    health_retry_seconds: float
    health_request_timeout_seconds: float
    health_check_interval_seconds: float
    recovery_attempts: int
    available_models: tuple[str, ...]
    default_model: str
    default_temperature: float
    default_top_p: float
    max_new_tokens: int
    chars_per_token_estimate: int
    max_static_repairs: int
    max_runtime_repairs: int
    mutation_instruction: str
    crossover_instruction: str


@dataclasses.dataclass(frozen=True)
class GenomeConfig:
    algo: str
    seed_network_xqc: str
    seed_network_td3: str
    xqc_rules_file: str
    td3_rules_file: str
    mock_xqc_files: tuple[str, ...]
    mock_td3_files: tuple[str, ...]
    max_actor_params: int
    max_xqc_relative_cost: float


@dataclasses.dataclass(frozen=True)
class IslandConfig:
    id: str
    strategy_prompt_file: str
    model: str
    temperature: float
    population_min: int
    population_max: int
    population_size: int
    token_allowance: int
    eval_step_allowance: int


@dataclasses.dataclass(frozen=True)
class IslandsConfig:
    count: int
    definitions: tuple[IslandConfig, ...]


@dataclasses.dataclass(frozen=True)
class EvolutionConfig:
    generations: int
    candidates_per_cycle: int
    elite_fraction: float
    crossover_probability: float
    random_seed_list: tuple[int, ...]
    memory_enabled: bool
    code_character_limit: int


@dataclasses.dataclass(frozen=True)
class MigrationConfig:
    enabled: bool
    schedule_fractions: tuple[float, ...]
    number_migrating: int
    selection_rule: str
    show_migrants_as: str
    max_inspiration_code_characters: int


@dataclasses.dataclass(frozen=True)
class EvaluationConfig:
    mode: str
    environment: str
    timesteps: int
    num_seeds: int
    eval_episodes: int
    eval_max_steps: int
    eval_seed: int
    xqc_seed: int
    xqc_eval_interval: int
    device: str
    python_cmd: str
    slurm_eval_script_xqc: str
    slurm_eval_script_td3: str
    slurm_eval_flags: str
    timeout_seconds: float
    max_concurrent_evals: int


@dataclasses.dataclass(frozen=True)
class ObjectivesConfig:
    primary_fitness: str
    minimize_param_count: bool
    per_island_budget_server_seconds: float
    per_island_budget_wall_seconds: float


@dataclasses.dataclass(frozen=True)
class SlurmConfig:
    partition: str
    cpu_features: str
    qos: str
    nodes: int
    tasks: int
    cpus_per_task: int
    memory: str
    time_limit: str
    probe_time_limit: str
    probe_wait_seconds: int
    probe_poll_interval_seconds: int
    array_task_count: int
    array_concurrency_limit: int
    job_name: str
    output_directory: str


@dataclasses.dataclass(frozen=True)
class ReportingConfig:
    plot_title: str
    plot_x_label: str
    plot_y_label: str
    plot_width_inches: float
    plot_height_inches: float
    plot_dpi: int
    plot_grid_alpha: float


@dataclasses.dataclass(frozen=True)
class AgenticConfig:
    paths: PathsConfig
    llm: LLMConfig
    genome: GenomeConfig
    islands: IslandsConfig
    evolution: EvolutionConfig
    migration: MigrationConfig
    evaluation: EvaluationConfig
    objectives: ObjectivesConfig
    slurm: SlurmConfig
    reporting: ReportingConfig
    experiments: Mapping[str, Mapping[str, Any]]
    condition: str
    source_path: str

    @property
    def active_islands(self) -> tuple[IslandConfig, ...]:
        return self.islands.definitions[:self.islands.count]

    @property
    def repo_root(self) -> Path:
        return (Path(self.source_path).parent / self.paths.repo_root).resolve()

    @property
    def results_directory(self) -> Path:
        return (self.repo_root / self.paths.results_directory).resolve()

    @property
    def hostname_file(self) -> Path:
        path = Path(self.paths.hostname_file)
        return path if path.is_absolute() else self.repo_root / path

    @property
    def seed_network_path(self) -> Path:
        rel = (
            self.genome.seed_network_xqc
            if self.genome.algo == "xqc"
            else self.genome.seed_network_td3
        )
        return self.repo_root / rel

    @property
    def rules_path(self) -> Path:
        rel = (
            self.genome.xqc_rules_file
            if self.genome.algo == "xqc"
            else self.genome.td3_rules_file
        )
        return self.repo_root / rel


_SECTION_TYPES = {
    "paths": PathsConfig,
    "llm": LLMConfig,
    "genome": GenomeConfig,
    "islands": IslandsConfig,
    "evolution": EvolutionConfig,
    "migration": MigrationConfig,
    "evaluation": EvaluationConfig,
    "objectives": ObjectivesConfig,
    "slurm": SlurmConfig,
    "reporting": ReportingConfig,
}


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _merge(base: dict[str, Any], override: Mapping[str, Any], path: str) -> None:
    if not isinstance(override, Mapping):
        raise ValueError(f"{path} must be a mapping.")
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {path}.{key}")
        if isinstance(base[key], dict) and isinstance(value, Mapping):
            _merge(base[key], value, f"{path}.{key}")
        else:
            base[key] = copy.deepcopy(value)


def _construct(model_type: type, values: Any, path: str):
    if not isinstance(values, Mapping):
        raise ValueError(f"{path} must be a mapping.")
    fields = {field.name: field for field in dataclasses.fields(model_type)}
    unknown = set(values) - fields.keys()
    if unknown:
        raise ValueError(f"Unknown configuration key: {path}.{sorted(unknown)[0]}")

    hints = __import__("typing").get_type_hints(model_type)
    missing = fields.keys() - values.keys()
    if missing:
        raise ValueError(f"Missing required configuration key: {path}.{sorted(missing)[0]}")

    parsed = {}
    for name, value in values.items():
        expected = hints[name]
        child_path = f"{path}.{name}"
        origin = get_origin(expected)
        args = get_args(expected)
        if dataclasses.is_dataclass(expected):
            value = _construct(expected, value, child_path)
        elif origin is tuple:
            if not isinstance(value, (tuple, list)):
                raise ValueError(f"{child_path} must be a list.")
            if len(args) == 2 and args[1] is Ellipsis:
                item_type = args[0]
            else:
                item_type = None
                if len(value) != len(args):
                    raise ValueError(f"{child_path} must contain {len(args)} values.")
            parsed_items = []
            for index, item in enumerate(value):
                current_type = item_type or args[index]
                item_path = f"{child_path}[{index}]"
                if dataclasses.is_dataclass(current_type):
                    item = _construct(current_type, item, item_path)
                else:
                    item = _coerce(item, current_type, item_path)
                parsed_items.append(item)
            value = tuple(parsed_items)
        elif origin in (dict, Mapping, ABCMapping):
            if not isinstance(value, Mapping):
                raise ValueError(f"{child_path} must be a mapping.")
            value = _freeze(copy.deepcopy(dict(value)))
        else:
            value = _coerce(value, expected, child_path)
        parsed[name] = value
    return model_type(**parsed)


def _coerce(value: Any, expected: type, path: str) -> Any:
    if expected is Any:
        return _freeze(value)
    if expected is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{path} must be a boolean.")
    elif expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path} must be an integer.")
    elif expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path} must be a number.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite.")
    elif expected is str:
        if not isinstance(value, str):
            raise ValueError(f"{path} must be a string.")
    else:
        raise TypeError(f"Unsupported config field type {expected!r} at {path}.")
    return value


def _env_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    mappings = {
        "AGENTIC_LOOP_LLM_BACKEND": ("llm", "backend"),
        "AGENTIC_LOOP_EVAL_MODE": ("evaluation", "mode"),
        "AGENTIC_LOOP_ALGO": ("genome", "algo"),
        "AGENTIC_LOOP_ENV": ("evaluation", "environment"),
        "AGENTIC_LOOP_SERVER_HOST": ("llm", "server_host"),
        "AGENTIC_LOOP_HEALTH_RETRY_SECONDS": ("llm", "health_retry_seconds"),
        "LLMGE_PORT": ("llm", "server_port"),
        "LLMGE_HOSTNAME_FILE": ("paths", "hostname_file"),
        "AGENTIC_LOOP_GENERATIONS": ("evolution", "generations"),
        "AGENTIC_LOOP_RESULTS_DIRECTORY": ("paths", "results_directory"),
        "AGENTIC_LOOP_RUN_DIRECTORY": ("paths", "run_directory"),
        "AGENTIC_LOOP_RESUME_DIRECTORY": ("paths", "resume_directory"),
    }
    for variable, (section, key) in mappings.items():
        if variable not in environ:
            continue
        raw_val = environ[variable]
        if section == "paths" or key in {"backend", "mode", "algo", "environment", "server_host"}:
            overrides.setdefault(section, {})[key] = raw_val
        else:
            overrides.setdefault(section, {})[key] = yaml.safe_load(raw_val)
    return overrides


def _validate(config: AgenticConfig) -> None:
    llm = config.llm
    if llm.backend not in {"local_server", "mock"}:
        raise ValueError("llm.backend must be 'local_server' or 'mock'.")
    if not 1 <= llm.server_port <= 65535:
        raise ValueError("llm.server_port must be between 1 and 65535.")
    if llm.request_timeout_seconds <= 0 or llm.retries < 0:
        raise ValueError("LLM request timeout must be positive and retries non-negative.")
    if llm.retry_backoff_seconds < 0:
        raise ValueError("llm.retry_backoff_seconds cannot be negative.")
    if llm.max_concurrent_requests < 1:
        raise ValueError("llm.max_concurrent_requests must be at least one.")
    if (
        llm.health_retry_seconds <= 0
        or llm.health_request_timeout_seconds <= 0
        or llm.health_check_interval_seconds <= 0
    ):
        raise ValueError("LLM health-check durations must be positive.")
    if llm.recovery_attempts < 1:
        raise ValueError("llm.recovery_attempts must be at least one.")
    if (
        not llm.available_models
        or len(set(llm.available_models)) != len(llm.available_models)
        or llm.default_model not in llm.available_models
    ):
        raise ValueError("llm.default_model must appear in llm.available_models.")
    if not 0 <= llm.default_top_p <= 1 or llm.default_temperature < 0:
        raise ValueError("LLM top_p must be in [0, 1] and temperature non-negative.")
    if llm.max_new_tokens < 1 or llm.chars_per_token_estimate < 1:
        raise ValueError("LLM token limits and estimation ratio must be positive.")
    if llm.max_static_repairs < 0 or llm.max_runtime_repairs < 0:
        raise ValueError("llm.max_static_repairs and max_runtime_repairs cannot be negative.")
    if not llm.generate_endpoint.startswith("/") or not llm.health_endpoint.startswith("/"):
        raise ValueError("LLM endpoints must begin with '/'.")
    if not llm.mutation_instruction.strip() or not llm.crossover_instruction.strip():
        raise ValueError("LLM mutation and crossover instructions are required.")

    genome = config.genome
    if genome.algo not in {"xqc", "td3"}:
        raise ValueError("genome.algo must be 'xqc' or 'td3'.")
    if genome.max_actor_params < 0 or genome.max_xqc_relative_cost < 0:
        raise ValueError("genome.max_actor_params and max_xqc_relative_cost cannot be negative.")
    if not genome.mock_xqc_files or not genome.mock_td3_files:
        raise ValueError("genome.mock_xqc_files and mock_td3_files cannot be empty.")

    islands = config.islands
    if not 1 <= islands.count <= len(islands.definitions):
        raise ValueError("islands.count must be between one and the definition count.")
    island_ids = [item.id for item in islands.definitions]
    if len(set(island_ids)) != len(island_ids):
        raise ValueError("island IDs must be unique.")
    if len(config.evolution.random_seed_list) < islands.count:
        raise ValueError("evolution.random_seed_list needs a seed for each active island.")
    for island in islands.definitions:
        if island.model not in llm.available_models:
            raise ValueError(f"island {island.id} model is not in llm.available_models.")
        if island.temperature < 0:
            raise ValueError(f"island {island.id} temperature cannot be negative.")
        if island.population_min < 1 or island.population_min > island.population_max:
            raise ValueError(f"island {island.id} population min/max are invalid.")
        if not island.population_min <= island.population_size <= island.population_max:
            raise ValueError(f"island {island.id} population_size is outside its min/max.")
        if island.token_allowance < 1 or island.eval_step_allowance < 1:
            raise ValueError(f"island {island.id} budgets must be positive.")

    evolution = config.evolution
    if evolution.generations < 1 or evolution.candidates_per_cycle < 1:
        raise ValueError("Evolution generation and candidate counts must be positive.")
    if not 0 < evolution.elite_fraction <= 1:
        raise ValueError("evolution.elite_fraction must be in (0, 1].")
    if not 0 <= evolution.crossover_probability <= 1:
        raise ValueError("evolution.crossover_probability must be in [0, 1].")
    if not evolution.random_seed_list or any(seed < 0 for seed in evolution.random_seed_list):
        raise ValueError("evolution.random_seed_list must contain non-negative seeds.")
    if evolution.code_character_limit < 100:
        raise ValueError("evolution.code_character_limit must be at least 100.")

    migration = config.migration
    if migration.number_migrating < 1:
        raise ValueError("migration.number_migrating must be positive.")
    if migration.selection_rule not in {"pareto_front_1", "pareto_front_2"}:
        raise ValueError("migration.selection_rule must be pareto_front_1 or pareto_front_2.")
    if migration.show_migrants_as not in {"parents_and_inspiration", "inspiration_only"}:
        raise ValueError("migration.show_migrants_as has an unsupported value.")
    if migration.max_inspiration_code_characters < 1:
        raise ValueError("migration.max_inspiration_code_characters must be positive.")
    if any(not 0 < fraction <= 1 for fraction in migration.schedule_fractions):
        raise ValueError("Migration schedule fractions must be in (0, 1].")

    ev = config.evaluation
    if ev.mode not in {"slurm", "local", "mock"}:
        raise ValueError("evaluation.mode must be 'slurm', 'local', or 'mock'.")
    if not ev.environment or ev.timesteps < 1 or ev.num_seeds < 1:
        raise ValueError("evaluation.environment, timesteps, and num_seeds must be valid.")
    if ev.eval_episodes < 1 or ev.eval_max_steps < 1 or ev.xqc_eval_interval < 1:
        raise ValueError("evaluation episodes/steps/interval must be positive.")
    if ev.timeout_seconds <= 0 or ev.max_concurrent_evals < 1:
        raise ValueError("evaluation.timeout_seconds and max_concurrent_evals must be positive.")

    obj = config.objectives
    if obj.primary_fitness not in {"mean_reward", "mean_distance", "mean_return_forward"}:
        raise ValueError(
            "objectives.primary_fitness must be mean_reward, mean_distance, or mean_return_forward."
        )
    if obj.per_island_budget_server_seconds <= 0 or obj.per_island_budget_wall_seconds <= 0:
        raise ValueError("Island time budgets must be positive.")

    slurm = config.slurm
    if not slurm.job_name or not slurm.output_directory:
        raise ValueError("slurm.job_name and slurm.output_directory are required.")
    if min(slurm.nodes, slurm.tasks, slurm.cpus_per_task, slurm.array_task_count, slurm.array_concurrency_limit) < 1:
        raise ValueError("Slurm CPU and array limits must be positive.")
    if slurm.probe_wait_seconds < 1 or slurm.probe_poll_interval_seconds < 1 or not slurm.memory:
        raise ValueError("Slurm memory and probe wait settings must be valid.")
    for label, limit in (("slurm.time_limit", slurm.time_limit), ("slurm.probe_time_limit", slurm.probe_time_limit)):
        fields = limit.split(":")
        if (
            len(fields) != 3
            or any(not field.isdigit() for field in fields)
            or int(fields[0]) < 0
            or not 0 <= int(fields[1]) < 60
            or not 0 <= int(fields[2]) < 60
        ):
            raise ValueError(f"{label} must use HH:MM:SS.")

    if config.reporting.plot_width_inches <= 0 or config.reporting.plot_height_inches <= 0:
        raise ValueError("Plot dimensions must be positive.")
    if config.reporting.plot_dpi < 1 or not 0 <= config.reporting.plot_grid_alpha <= 1:
        raise ValueError("Invalid plot DPI or grid alpha.")

    required_files = [
        genome.seed_network_xqc,
        genome.seed_network_td3,
        genome.xqc_rules_file,
        genome.td3_rules_file,
        ev.slurm_eval_script_xqc,
        ev.slurm_eval_script_td3,
        *genome.mock_xqc_files,
        *genome.mock_td3_files,
        *(island.strategy_prompt_file for island in islands.definitions),
    ]
    for file_name in required_files:
        if not (config.repo_root / file_name).is_file():
            raise ValueError(f"Configured file does not exist: {file_name}")


def load_config(
    config_path: str | os.PathLike | None = None,
    condition: str | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> AgenticConfig:
    """Load base YAML, apply one experiment and approved overrides, then validate."""
    env = os.environ if environ is None else environ
    source = Path(config_path or env.get("CONFIG") or DEFAULT_CONFIG).expanduser().resolve()
    selected_condition = condition or env.get("CONDITION") or "base"
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read config file {source}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    expected_keys = set(_SECTION_TYPES) | {"experiments"}
    if set(raw) != expected_keys:
        unknown = set(raw) - expected_keys
        missing = expected_keys - set(raw)
        if unknown:
            raise ValueError(f"Unknown configuration key: {sorted(unknown)[0]}")
        raise ValueError(f"Missing required configuration key: {sorted(missing)[0]}")

    experiments = raw["experiments"]
    if not isinstance(experiments, dict):
        raise ValueError("experiments must be a mapping of condition names to overrides.")
    base_values = {key: copy.deepcopy(value) for key, value in raw.items() if key != "experiments"}

    for experiment_name, experiment_override in experiments.items():
        if not isinstance(experiment_name, str) or not experiment_name:
            raise ValueError("Experiment condition names must be non-empty strings.")
        candidate_values = copy.deepcopy(base_values)
        _merge(candidate_values, experiment_override, "experiments." + experiment_name)
        _validate(_build_config(candidate_values, experiments, experiment_name, str(source)))

    raw = base_values
    if selected_condition != "base":
        if selected_condition not in experiments:
            raise ValueError(f"Unknown experiment condition: {selected_condition}")
        _merge(raw, experiments[selected_condition], "experiments." + selected_condition)

    _merge(raw, _env_overrides(env), "environment")
    if overrides:
        _merge(raw, overrides, "overrides")

    config = _build_config(raw, experiments, selected_condition, str(source))
    _validate(config)
    return config


def _build_config(
    values: dict[str, Any],
    experiments: dict[str, Any],
    condition: str,
    source_path: str,
) -> AgenticConfig:
    config_values = {
        section: _construct(model_type, values[section], section)
        for section, model_type in _SECTION_TYPES.items()
    }
    return AgenticConfig(
        **config_values,
        experiments=_freeze(copy.deepcopy(experiments)),
        condition=condition,
        source_path=source_path,
    )


def to_plain_data(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: to_plain_data(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if field.name not in {"condition", "source_path", "experiments"}
        }
    if isinstance(value, Mapping):
        return {key: to_plain_data(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [to_plain_data(item) for item in value]
    return value


def _check_sinfo(config: AgenticConfig) -> None:
    slurm = config.slurm
    if not slurm.partition and not slurm.cpu_features and not slurm.qos:
        return
    try:
        result = subprocess.run(
            ["sinfo", "-h", "-o", "%P|%f"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Could not validate Slurm settings with sinfo: {exc}") from exc

    partitions = set()
    pairs = set()
    for line in result.stdout.splitlines():
        partition, _, feature_list = line.partition("|")
        partition = partition.rstrip("*").strip()
        if not partition:
            continue
        partitions.add(partition)
        features = {feature.strip() for feature in feature_list.split(",") if feature.strip()}
        pairs.update((partition, feature) for feature in features)

    if slurm.partition and slurm.partition not in partitions:
        raise ValueError(f"Slurm partition {slurm.partition!r} was not listed by sinfo.")
    if slurm.cpu_features and slurm.partition and (slurm.partition, slurm.cpu_features) not in pairs:
        raise ValueError(
            f"Slurm feature {slurm.cpu_features!r} was not advertised for "
            f"partition {slurm.partition!r} by sinfo."
        )
    if slurm.qos and slurm.partition:
        try:
            partition_info = subprocess.run(
                ["scontrol", "show", "partition", slurm.partition],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(
                f"Could not validate Slurm QoS for partition {slurm.partition!r}: {exc}"
            ) from exc
        allowed_qos = next(
            (token.partition("=")[2] for token in partition_info.stdout.split() if token.startswith("AllowQos=")),
            "",
        )
        if allowed_qos and allowed_qos != "ALL" and slurm.qos not in allowed_qos.split(","):
            raise ValueError(
                f"Slurm QoS {slurm.qos!r} is not allowed for partition {slurm.partition!r}."
            )


def _sbatch_flags(config: AgenticConfig, probe: bool) -> list[str]:
    _check_sinfo(config)
    slurm = config.slurm
    output_directory = (config.repo_root / slurm.output_directory).resolve()
    output_path = output_directory / ("%j.out" if probe else "%A_%a.out")
    job_name = slurm.job_name + "-probe" if probe else slurm.job_name
    flags = []
    if slurm.partition:
        flags.append(f"--partition={slurm.partition}")
    if slurm.cpu_features:
        flags.append(f"--constraint={slurm.cpu_features}")
    if slurm.qos:
        flags.append(f"--qos={slurm.qos}")
    flags.extend([
        f"--nodes={slurm.nodes}",
        f"--ntasks={slurm.tasks}",
        f"--cpus-per-task={slurm.cpus_per_task}",
        f"--mem={slurm.memory}",
        f"--time={slurm.probe_time_limit if probe else slurm.time_limit}",
        f"--job-name={job_name}",
        f"--output={output_path}",
    ])
    if not probe:
        array_end = slurm.array_task_count - 1
        flags.append(f"--array=0-{array_end}%{slurm.array_concurrency_limit}")
    return flags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML config path; defaults to CONFIG.")
    parser.add_argument("--emit-sbatch", metavar="CONDITION", help="Validate config and print sbatch flags.")
    parser.add_argument("--probe", action="store_true", help="Emit flags for a short health probe.")
    parser.add_argument("--prepare-slurm", action="store_true", help="Create configured Slurm log directory.")
    parser.add_argument("--emit-probe-wait", action="store_true", help="Print probe wait timeout seconds.")
    parser.add_argument("--emit-output-directory", action="store_true", help="Print configured Slurm log directory.")
    parser.add_argument("--emit-backend", action="store_true", help="Print configured LLM backend.")
    parser.add_argument("--emit-probe-poll-interval", action="store_true", help="Print probe polling interval.")
    parser.add_argument("--print", action="store_true", help="Print resolved effective YAML.")
    args = parser.parse_args(argv)
    try:
        condition = args.emit_sbatch or os.environ.get("CONDITION")
        config = load_config(args.config, condition)
        if args.emit_sbatch:
            print("\n".join(_sbatch_flags(config, args.probe)))
        if args.prepare_slurm:
            (config.repo_root / config.slurm.output_directory).mkdir(parents=True, exist_ok=True)
        if args.emit_probe_wait:
            print(config.slurm.probe_wait_seconds)
        if args.emit_output_directory:
            print((config.repo_root / config.slurm.output_directory).resolve())
        if args.emit_backend:
            print(config.llm.backend)
        if args.emit_probe_poll_interval:
            print(config.slurm.probe_poll_interval_seconds)
        if args.print:
            print(yaml.safe_dump(to_plain_data(config), sort_keys=False))
        if not any((
            args.emit_sbatch,
            args.prepare_slurm,
            args.emit_probe_wait,
            args.emit_output_directory,
            args.emit_backend,
            args.emit_probe_poll_interval,
            args.print,
        )):
            parser.error("Choose an --emit-* flag, --prepare-slurm, or --print.")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"configuration error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
