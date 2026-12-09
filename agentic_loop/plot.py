"""Plot reward progress and Reward-vs-ParamCount Pareto front from run.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from agentic_loop.config import load_config


def _pareto_mask(points: list[tuple[float, float]]) -> list[bool]:
    """True for points not dominated on (maximize reward, minimize param_count)."""
    mask = []
    for i, (reward_i, params_i) in enumerate(points):
        dominated = any(
            j != i
            and reward_j >= reward_i
            and params_j <= params_i
            and (reward_j > reward_i or params_j < params_i)
            for j, (reward_j, params_j) in enumerate(points)
        )
        mask.append(not dominated)
    return mask


def plot_run(
    log_path: Path,
    output_path: Path | None,
    config_path: str | None,
    condition: str | None,
) -> Path:
    config = load_config(config_path, condition)
    log = json.loads(log_path.read_text(encoding="utf-8"))
    fig, (ax_gen, ax_pareto) = plt.subplots(
        1,
        2,
        figsize=(
            config.reporting.plot_width_inches,
            config.reporting.plot_height_inches,
        ),
    )

    island_names = [item.id for item in config.active_islands]
    valid_points: list[tuple[float, float, str, bool]] = []
    for island_id in island_names:
        per_generation: dict[int, float] = {}
        for candidate in log["candidates"]:
            if candidate["island_id"] != island_id:
                continue
            reward = candidate["fitness"].get("mean_reward")
            params = candidate["fitness"].get("param_count")
            if reward is not None:
                generation = candidate["generation"]
                previous = per_generation.get(generation, float("-inf"))
                per_generation[generation] = max(previous, float(reward))
                if params is not None:
                    valid_points.append((
                        float(reward),
                        float(params),
                        island_id,
                        bool(candidate.get("repaired")),
                    ))
        if per_generation:
            points = sorted(per_generation.items())
            ax_gen.plot(
                [item[0] for item in points],
                [item[1] for item in points],
                marker="o",
                label=island_id,
            )

    migration_generations = sorted({item["generation"] for item in log["migrations"]})
    for index, generation in enumerate(migration_generations):
        ax_gen.axvline(
            generation,
            color="gray",
            linestyle="--",
            alpha=0.6,
            label="migration" if index == 0 else None,
        )

    ax_gen.set(
        title=f"{config.reporting.plot_title} ({log.get('environment', '')})",
        xlabel=config.reporting.plot_x_label,
        ylabel=config.reporting.plot_y_label,
    )
    ax_gen.grid(alpha=config.reporting.plot_grid_alpha)
    if ax_gen.get_legend_handles_labels()[0]:
        ax_gen.legend()

    if valid_points:
        pareto = _pareto_mask([(r, p) for r, p, _, _ in valid_points])
        for (reward, params, _, repaired), on_front in zip(valid_points, pareto):
            ax_pareto.scatter(
                params,
                reward,
                marker="*" if repaired else "o",
                s=90 if on_front else 40,
                edgecolors="black" if on_front else "none",
                alpha=0.9 if on_front else 0.5,
            )
        front_pts = sorted(
            [(params, reward) for (reward, params, _, _), on_front in zip(valid_points, pareto) if on_front]
        )
        if len(front_pts) > 1:
            ax_pareto.plot(
                [p for p, _ in front_pts],
                [r for _, r in front_pts],
                linestyle="--",
                color="black",
                alpha=0.6,
                label="Pareto front",
            )
    ax_pareto.set(
        title="Reward vs. Actor Parameter Count",
        xlabel="Actor parameters",
        ylabel="Mean reward",
    )
    ax_pareto.grid(alpha=config.reporting.plot_grid_alpha)
    if ax_pareto.get_legend_handles_labels()[0]:
        ax_pareto.legend()

    fig.tight_layout()
    destination = output_path if output_path else log_path.with_name("fitness.png")
    fig.savefig(destination, dpi=config.reporting.plot_dpi)
    plt.close(fig)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Path to a run.json file.")
    parser.add_argument("--output", type=Path, help="Optional PNG path.")
    parser.add_argument("--config", help="YAML config path; defaults to CONFIG.")
    parser.add_argument("--condition", help="Experiment condition; defaults to CONDITION.")
    args = parser.parse_args(argv)
    try:
        print(plot_run(args.log, args.output, args.config, args.condition))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"plot failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
